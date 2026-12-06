#include <Arduino.h>
#include <WiFi.h>
#include <esp_camera.h>
#include <esp_heap_caps.h>
#include <esp_http_server.h>
#include <img_converters.h>
#include "kws_model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#if __has_include("kws_test_data.h")
#include "kws_test_data.h"
#define KWS_HAS_TEST_SAMPLES 1
#else
#define KWS_HAS_TEST_SAMPLES 0
#endif

namespace {
constexpr int kImageHeight = 128;
constexpr int kImageWidth = 128;
constexpr int kImageChannels = 3;
constexpr int kImageSize = 128;
constexpr int kCaptureSize = 240;
constexpr size_t kArenaBytes = 2 * 1024 * 1024;

tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;

template <typename Store>
void crop(const camera_fb_t* fb, int size, Store store) {
  const int side = fb->height, x0 = (fb->width - side) / 2;
  for (int y = 0; y < size; ++y)
    for (int x = 0; x < size; ++x) {
      const int i = ((y * side / size) * fb->width + x0 + x * side / size) * 2;
      const uint16_t p = (fb->buf[i] << 8) | fb->buf[i + 1];  // RGB565, high byte first
      store(y * size + x, ((p >> 11) & 31) * 255 / 31, ((p >> 5) & 63) * 255 / 63,
            (p & 31) * 255 / 31);
    }
}

esp_err_t CaptureHandler(httpd_req_t* req) {
  static uint8_t* bgr = (uint8_t*)heap_caps_malloc(kCaptureSize * kCaptureSize * 3, MALLOC_CAP_SPIRAM);
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) return httpd_resp_send_500(req);
  crop(fb, kCaptureSize, [](int i, uint8_t r, uint8_t g, uint8_t b) {
    bgr[i * 3] = b; bgr[i * 3 + 1] = g; bgr[i * 3 + 2] = r;
  });
  esp_camera_fb_return(fb);
  uint8_t* jpg; size_t len;
  fmt2jpg(bgr, kCaptureSize * kCaptureSize * 3, kCaptureSize, kCaptureSize, PIXFORMAT_RGB888, 92, &jpg, &len);
  httpd_resp_set_type(req, "image/jpeg");
  esp_err_t res = httpd_resp_send(req, (const char*)jpg, len);
  free(jpg);
  return res;
}

void setup() {
  Serial.begin(115200);

  static tflite::MicroMutableOpResolver<13> resolver;
  resolver.AddConv2D(); resolver.AddDepthwiseConv2D(); resolver.AddFullyConnected();
  resolver.AddMaxPool2D(); resolver.AddSoftmax(); resolver.AddMean(); resolver.AddReshape();
  resolver.AddAdd(); resolver.AddPad(); resolver.AddMul();
  resolver.AddShape(); resolver.AddStridedSlice(); resolver.AddPack();
  uint8_t* arena = (uint8_t*)heap_caps_malloc(kArenaBytes, MALLOC_CAP_SPIRAM);
  static tflite::MicroInterpreter interp(tflite::GetModel(kKwsModel), resolver, arena, kArenaBytes);
  interpreter = &interp;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Model setup failed (missing operator? see message above)");
    while (true) delay(1000);
  }
  interpreter->AllocateTensors();
  input = interpreter->input(0);
  output = interpreter->output(0);

  camera_config_t c = {};
  c.pin_pwdn = -1; c.pin_reset = -1; c.pin_xclk = 10; c.pin_sccb_sda = 40; c.pin_sccb_scl = 39;
  c.pin_d7 = 48; c.pin_d6 = 11; c.pin_d5 = 12; c.pin_d4 = 14;
  c.pin_d3 = 16; c.pin_d2 = 18; c.pin_d1 = 17; c.pin_d0 = 15;
  c.pin_vsync = 38; c.pin_href = 47; c.pin_pclk = 13;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_QVGA;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  esp_camera_init(&c);

  WiFi.softAP("ASL-Camera", "asl-camera-635");
  httpd_handle_t server;
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.stack_size = 8192;
  httpd_start(&server, &config);
  httpd_uri_t capture = {"/capture", HTTP_GET, CaptureHandler, nullptr};
  httpd_register_uri_handler(server, &capture);
}

void loop() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) return;
  const float scale = input->params.scale;
  const int zero = input->params.zero_point;
  crop(fb, kImageSize, [&](int i, uint8_t r, uint8_t g, uint8_t b) {
    const uint8_t rgb[3] = {r, g, b};
    for (int c = 0; c < 3; ++c)
      input->data.int8[i * 3 + c] = constrain(lroundf(rgb[c] / 255.0f / scale) + zero, -128, 127);
  });
  esp_camera_fb_return(fb);

  const uint32_t start = millis();
  interpreter->Invoke();
  int best = 0;
  for (int i = 1; i < kKwsLabelCount; ++i)
    if (output->data.int8[i] > output->data.int8[best]) best = i;
  const float confidence = (output->data.int8[best] - output->params.zero_point) * output->params.scale;
  Serial.printf("%s (%.2f, %lu ms)\n", kKwsLabels[best], confidence, millis() - start);
}
