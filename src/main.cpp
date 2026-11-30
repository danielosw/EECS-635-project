// Standalone ASL image classifier: XIAO ESP32S3 Sense, Arduino ESP32 2.0.17.
#include <Arduino.h>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <esp_err.h>
#include <esp_heap_caps.h>
#include <esp_system.h>

// Shared demo credentials; change them before using this AP in an untrusted area.
const char* ssid = "ASL-Camera";
const char* password = "asl-camera-635";

namespace {
std::atomic<const char*> stage{"boot"};
std::atomic<const char*> last_error{"none"};

void Log(const char* tag, const char* format, ...) {
  char message[224];
  va_list args;
  va_start(args, format);
  vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  Serial.printf("[%8lu] [%s] %s\n", static_cast<unsigned long>(millis()), tag, message);
}

void StatusTask(void*) {
  for (;;) {
    Log("STATUS", "stage=%s; last_error=%s; free_heap=%u; uptime=%lu s",
        stage.load(), last_error.load(), ESP.getFreeHeap(),
        static_cast<unsigned long>(millis()/1000));
    vTaskDelay(pdMS_TO_TICKS(3000));
  }
}

void BeginConsole() {
  Serial.begin(115200);
  Serial.setDebugOutput(true);
  uint32_t start = millis();
  do {
    Log("BOOT", "ASL image classifier; waiting for USB serial monitor (115200 baud)");
    delay(250);
  } while (!Serial && millis() - start < 5000);
  Log("BOOT", "build=%s %s; reset_reason=%d; CPU=%u MHz; free_heap=%u",
      __DATE__, __TIME__, int(esp_reset_reason()), ESP.getCpuFreqMHz(), ESP.getFreeHeap());
  if (xTaskCreate(StatusTask, "AslStatus", 3072, nullptr, 1, nullptr) != pdPASS)
    Log("ERROR", "Could not start periodic status task");
}
}  // namespace

#if __has_include("kws_model_data.h")
#include "kws_model_data.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <esp_camera.h>
#include <esp_http_server.h>
#include <img_converters.h>
#include <WiFi.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {
constexpr int kImageHeight = 128;
constexpr int kImageWidth = 128;
constexpr int kImageChannels = 3;
constexpr size_t kArenaBytes = 2 * 1024 * 1024;
constexpr int kLed = 21;  // Active low.
constexpr float kConfidenceThreshold = 0.50f;
uint8_t* arena = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor *input = nullptr, *output = nullptr;
httpd_handle_t videoServer = nullptr;
bool ready = false;

bool Fail(const char* message) {
  last_error.store(message);
  Log("ERROR", "%s (stage=%s)", message, stage.load());
  digitalWrite(kLed, HIGH);
  return false;
}

bool InitModel() {
  stage.store("model: schema and operators");
  Log("MODEL", "Loading %u bytes; tensor arena capacity=%u bytes",
      unsigned(sizeof(kKwsModel)), unsigned(kArenaBytes));
  const tflite::Model* model = tflite::GetModel(kKwsModel);
  if (model->version() != TFLITE_SCHEMA_VERSION) return Fail("Model schema mismatch.");

  arena = static_cast<uint8_t*>(
      heap_caps_aligned_alloc(16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (arena == nullptr) return Fail("Could not allocate tensor arena in PSRAM.");

  static tflite::MicroMutableOpResolver<5> resolver;
  if (resolver.AddConv2D() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddMaxPool2D() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk ||
      resolver.AddMean() != kTfLiteOk)
    return Fail("Operator registration failed.");

  static tflite::MicroInterpreter instance(model, resolver, arena, kArenaBytes);
  interpreter = &instance;
  stage.store("model: AllocateTensors");
  if (interpreter->AllocateTensors() != kTfLiteOk)
    return Fail("Tensor arena allocation failed; increase kArenaBytes.");
  input = interpreter->input(0);
  output = interpreter->output(0);
  if (input->type != kTfLiteInt8 || input->dims->size != 4 ||
      input->dims->data[0] != 1 || input->dims->data[1] != kImageHeight ||
      input->dims->data[2] != kImageWidth || input->dims->data[3] != kImageChannels ||
      output->type != kTfLiteInt8 || output->dims->size != 2 ||
      output->dims->data[0] != 1 || output->dims->data[1] != kKwsLabelCount ||
      input->params.scale <= 0 || output->params.scale <= 0)
    return Fail("Tensor contract mismatch. Re-export the ASL model.");

  Log("MODEL", "Input int8 [1,%d,%d,%d] scale=%.8f zero=%d; %d labels",
      kImageHeight, kImageWidth, kImageChannels,
      input->params.scale, input->params.zero_point, kKwsLabelCount);
  return true;
}

bool InitCamera() {
  stage.store("camera: init");
  camera_config_t config = {};
  config.pin_pwdn = -1;
  config.pin_reset = -1;
  config.pin_xclk = 10;
  config.pin_sccb_sda = 40;
  config.pin_sccb_scl = 39;
  config.pin_d7 = 48;
  config.pin_d6 = 11;
  config.pin_d5 = 12;
  config.pin_d4 = 14;
  config.pin_d3 = 16;
  config.pin_d2 = 18;
  config.pin_d1 = 17;
  config.pin_d0 = 15;
  config.pin_vsync = 38;
  config.pin_href = 47;
  config.pin_pclk = 13;
  config.xclk_freq_hz = 20000000;
  config.ledc_timer = LEDC_TIMER_0;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.pixel_format = PIXFORMAT_RGB565;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 12;
  config.fb_count = 2;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;

  esp_err_t error = esp_camera_init(&config);
  if (error != ESP_OK) {
    Log("CAMERA", "Initialization failed: %s (0x%x)", esp_err_to_name(error),
        unsigned(error));
    return Fail("Camera initialization failed.");
  }
  Log("CAMERA", "RGB565 camera ready at QVGA");
  return true;
}

esp_err_t IndexHandler(httpd_req_t* request) {
  static const char page[] =
      "<!doctype html><html><head><meta name='viewport' "
      "content='width=device-width,initial-scale=1'><title>ASL camera</title>"
      "<style>body{font-family:sans-serif;text-align:center;margin:1rem;background:#111;color:#eee}"
      "img{width:min(100%,640px);height:auto}</style></head>"
      "<body><h1>ASL camera</h1><img src='/stream' alt='Live camera stream'></body></html>";
  httpd_resp_set_type(request, "text/html");
  return httpd_resp_send(request, page, HTTPD_RESP_USE_STRLEN);
}

esp_err_t StreamHandler(httpd_req_t* request) {
  static const char* contentType = "multipart/x-mixed-replace;boundary=frame";
  static const char* boundary = "\r\n--frame\r\n";
  static const char* partHeader =
      "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

  esp_err_t result = httpd_resp_set_type(request, contentType);
  while (result == ESP_OK) {
    camera_fb_t* frame = esp_camera_fb_get();
    if (frame == nullptr) {
      Log("VIDEO", "Camera capture failed while streaming");
      return ESP_FAIL;
    }

    uint8_t* jpeg = nullptr;
    size_t jpegLength = 0;
    const bool converted = frame2jpg(frame, 80, &jpeg, &jpegLength);
    esp_camera_fb_return(frame);
    if (!converted || jpeg == nullptr) {
      free(jpeg);
      Log("VIDEO", "JPEG conversion failed");
      return ESP_FAIL;
    }

    char header[64];
    const int headerLength = snprintf(header, sizeof(header), partHeader,
                                      static_cast<unsigned>(jpegLength));
    if (headerLength < 0 || static_cast<size_t>(headerLength) >= sizeof(header)) {
      free(jpeg);
      return ESP_FAIL;
    }
    result = httpd_resp_send_chunk(request, boundary, strlen(boundary));
    if (result == ESP_OK)
      result = httpd_resp_send_chunk(request, header, headerLength);
    if (result == ESP_OK)
      result = httpd_resp_send_chunk(request, reinterpret_cast<const char*>(jpeg),
                                     jpegLength);
    free(jpeg);
  }
  return result;
}

bool StartVideoServer() {
  stage.store("network: video access point");
  WiFi.mode(WIFI_AP);
  if (!WiFi.softAP(ssid, password))
    return Fail("Could not start camera Wi-Fi access point.");

  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.max_uri_handlers = 2;
  if (httpd_start(&videoServer, &config) != ESP_OK)
    return Fail("Could not start camera video server.");

  httpd_uri_t indexUri = {};
  indexUri.uri = "/";
  indexUri.method = HTTP_GET;
  indexUri.handler = IndexHandler;
  if (httpd_register_uri_handler(videoServer, &indexUri) != ESP_OK)
    return Fail("Could not register camera page.");

  httpd_uri_t streamUri = {};
  streamUri.uri = "/stream";
  streamUri.method = HTTP_GET;
  streamUri.handler = StreamHandler;
  if (httpd_register_uri_handler(videoServer, &streamUri) != ESP_OK)
    return Fail("Could not register video stream.");

  const String ip = WiFi.softAPIP().toString();
  Log("VIDEO", "Wi-Fi SSID: %s; password: %s", ssid, password);
  Log("VIDEO", "Open http://%s/ to view the live camera", ip.c_str());
  return true;
}

int8_t QuantizePixel(uint8_t pixel) {
  const float normalized = pixel / 255.0f;
  int quantized = static_cast<int>(
      floorf(normalized / input->params.scale + 0.5f)) + input->params.zero_point;
  if (quantized < -128) quantized = -128;
  if (quantized > 127) quantized = 127;
  return static_cast<int8_t>(quantized);
}

bool PrepareInput(const camera_fb_t* frame) {
  stage.store("image: preprocess");
  if (frame == nullptr || frame->format != PIXFORMAT_RGB565 ||
      frame->width == 0 || frame->height == 0 ||
      frame->len < frame->width * frame->height * sizeof(uint16_t))
    return Fail("Invalid RGB565 camera frame.");

  const uint16_t* pixels = reinterpret_cast<const uint16_t*>(frame->buf);
  int8_t* tensor = input->data.int8;
  for (int y = 0; y < kImageHeight; ++y) {
    const size_t source_y = static_cast<size_t>(y) * frame->height / kImageHeight;
    for (int x = 0; x < kImageWidth; ++x) {
      const size_t source_x = static_cast<size_t>(x) * frame->width / kImageWidth;
      const uint16_t pixel = pixels[source_y * frame->width + source_x];
      const uint8_t red = ((pixel >> 11) & 0x1f) * 255 / 31;
      const uint8_t green = ((pixel >> 5) & 0x3f) * 255 / 63;
      const uint8_t blue = (pixel & 0x1f) * 255 / 31;
      const size_t offset = (static_cast<size_t>(y) * kImageWidth + x) * kImageChannels;
      tensor[offset] = QuantizePixel(red);
      tensor[offset + 1] = QuantizePixel(green);
      tensor[offset + 2] = QuantizePixel(blue);
    }
  }
  return true;
}

bool InvokeModel() {
  stage.store("model: invoke");
  const uint32_t start = micros();
  const TfLiteStatus status = interpreter->Invoke();
  Log("MODEL", "Invoke status=%d, %lu ms", int(status),
      static_cast<unsigned long>((micros()-start)/1000));
  return status == kTfLiteOk;
}

float Score(int index) {
  return (int(output->data.int8[index]) - output->params.zero_point) *
         output->params.scale;
}

void ClassifyFrame(const camera_fb_t* frame) {
  if (!PrepareInput(frame)) return;
  if (!InvokeModel()) {
    Fail("Model invocation failed.");
    return;
  }

  int best = 0;
  for (int i = 1; i < kKwsLabelCount; ++i)
    if (Score(i) > Score(best)) best = i;
  const float confidence = Score(best);
  const bool accepted = confidence >= kConfidenceThreshold;
  digitalWrite(kLed, accepted ? LOW : HIGH);
  Serial.printf("Prediction: %s (confidence=%.3f, %s)\n",
                kKwsLabels[best], confidence, accepted ? "accepted" : "uncertain");
  last_error.store("none");
  stage.store("ready");
}
}  // namespace

void setup() {
  pinMode(kLed, OUTPUT);
  digitalWrite(kLed, HIGH);
  BeginConsole();
  Log("BOOT", "Starting ASL model and camera initialization");
  ready = InitModel() && InitCamera() && StartVideoServer();
  if (ready) {
    stage.store("ready");
    Log("READY", "Show an ASL gesture to the camera");
  } else {
    stage.store("halted: initialization failed");
    Log("ERROR", "Initialization failed; periodic STATUS messages will repeat the error");
  }
}

void loop() {
  if (!ready) {
    delay(1000);
    return;
  }
  stage.store("camera: capture");
  camera_fb_t* frame = esp_camera_fb_get();
  if (frame == nullptr) {
    Fail("Camera capture failed; retrying.");
    delay(250);
    return;
  }
  ClassifyFrame(frame);
  esp_camera_fb_return(frame);
  delay(100);
}
#else
void setup() {
  BeginConsole();
  stage.store("halted: no exported model");
  last_error.store("Run src/eecs_635_project/main.py to train and export the ASL model");
}
void loop() {
  Serial.println("No ASL model. Run src/eecs_635_project/main.py, then rebuild/upload.");
  delay(3000);
}
#endif
