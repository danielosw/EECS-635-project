#include <Arduino.h>
#include <WiFi.h>
#include <esp_camera.h>
#include <esp_heap_caps.h>
#include <esp_http_server.h>
#include <img_converters.h>
#include <utility>
#include "asl_model.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"


//Settings
constexpr float kMinConfidence = 1.0f * kTrackMinConfidence; //Sets the min thresh for hand detection
constexpr float kBoxSmoothing = 0.6f; //Sets how fast the camera crops the image
constexpr float kLetterSmoothing = 0.5f; //Sets how much the model trusts new frames
constexpr int N = kKpInputSize;

//Two models 
//kp is for generating the hand landmarks
//Letters is for finding asl letters from those landmarks
tflite::MicroInterpreter *kp, *letters;
int8_t to_input[256];       
SemaphoreHandle_t result_lock;     
uint8_t *view, *seen;                 
float points[42];                     
int label = -1;
float confidence = 0;
uint32_t ms = 0;

//This prints an error message forever. It is used when setup fails
void Fail(const char* msg) { while (true) { Serial.println(msg); delay(2000); } }

//This is used to crop the camera images down to just the hand
//cx and cy are the center coords of where to crop 
//L is the size of a side of the square to crop
template <typename Store>
void Crop(const camera_fb_t* fb, float cx, float cy, float L, int size, Store store) {
  const int side = fb->height, x0 = (fb->width - side) / 2;
  for (int y = 0; y < size; ++y) {
    const int sy = constrain((int)floorf(cy - L / 2 + (y + 0.5f) * L / size), 0, side - 1);
    for (int x = 0; x < size; ++x) {
      const int sx = constrain((int)floorf(cx - L / 2 + (x + 0.5f) * L / size), 0, side - 1);
      const uint8_t* q = fb->buf + (sy * fb->width + x0 + sx) * 2;
      const uint16_t p = (q[0] << 8) | q[1];
      store(y * size + x, ((p >> 11) & 31) * 255 / 31, ((p >> 5) & 63) * 255 / 63, (p & 31) * 255 / 31);
    }
  }
}

//Code for sending camera data over http
esp_err_t SendJpeg(httpd_req_t* req, const uint8_t* bgr, int size) {
  uint8_t* jpg = nullptr; size_t len = 0;
  if (!fmt2jpg((uint8_t*)bgr, size * size * 3, size, size, PIXFORMAT_RGB888, 70, &jpg, &len)) return httpd_resp_send_500(req);
  httpd_resp_set_type(req, "image/jpeg");
  const esp_err_t res = httpd_resp_send(req, (const char*)jpg, len);
  free(jpg);
  return res;
}

//This sends the last frame the model saw
//This is what populates the live view of the camera
esp_err_t FrameHandler(httpd_req_t* req) {
  char l[16], c[16], t[16], p[42 * 8];
  xSemaphoreTake(result_lock, portMAX_DELAY);
  snprintf(l, sizeof(l), "%s", label >= 0 ? kLabels[label] : "-");
  snprintf(c, sizeof(c), "%.3f", confidence);
  snprintf(t, sizeof(t), "%lu", (unsigned long)ms);
  for (int i = 0, n = 0; i < 42; ++i) n += snprintf(p + n, sizeof(p) - n, i ? ",%.3f" : "%.3f", points[i]);
  httpd_resp_set_hdr(req, "X-Label", l);
  httpd_resp_set_hdr(req, "X-Confidence", c);
  httpd_resp_set_hdr(req, "X-Ms", t);
  httpd_resp_set_hdr(req, "X-Points", p);
  const esp_err_t res = SendJpeg(req, seen, N);
  xSemaphoreGive(result_lock);
  return res;
}

//This is used to reserve a block of memory for a model
tflite::MicroInterpreter* Load(const unsigned char* model, size_t bytes, uint32_t caps, tflite::MicroOpResolver& ops) {
  uint8_t* arena = (uint8_t*)heap_caps_malloc(bytes, caps);
  auto* it = arena ? new tflite::MicroInterpreter(tflite::GetModel(model), ops, arena, bytes) : nullptr;
  if (!it || it->AllocateTensors() != kTfLiteOk) Fail("Model setup failed");
  return it;
}


//This converts the heatmaps the model outputs into 21 hand points
float Decode(const TfLiteTensor* out, float* pts) {
  const int8_t* hm = out->data.int8;
  const float s = out->params.scale;
  constexpr int H = kHeatmapSize;
  float conf = 0;
  for (int j = 0; j < 21; ++j) {
    int best = 0;
    for (int k = 1; k < H * H; ++k) if (hm[k * 21 + j] > hm[best * 21 + j]) best = k;
    const int top = hm[best * 21 + j], r = best / H, c = best % H;
    float total = 0, w = 0, x = 0, y = 0;
    for (int k = 0; k < H * H; ++k) total += expf((hm[k * 21 + j] - top) * s);
    conf += 1.0f / total / 21;
    for (int rr = max(r - 1, 0); rr <= min(r + 1, H - 1); ++rr)
      for (int cc = max(c - 1, 0); cc <= min(c + 1, H - 1); ++cc) {
        const float e = expf((hm[(rr * H + cc) * 21 + j] - top) * s);
        w += e; x += e * (cc + 0.5f); y += e * (rr + 0.5f);
      }
    pts[2 * j] = x / w / H;
    pts[2 * j + 1] = y / w / H;
  }
  return conf;
}

//This converts the 21 hand points into 65 features for the model to learn
void Features(const float* pts, float* f) {
  static const uint8_t kPairs[23][2] = {
      {4, 8}, {4, 12}, {4, 16}, {4, 20}, {8, 12}, {8, 16}, {8, 20}, {12, 16}, {12, 20}, {16, 20},
      {4, 5}, {4, 6}, {4, 9}, {4, 10}, {4, 13}, {4, 14}, {4, 17}, {4, 18},
      {4, 2}, {8, 5}, {12, 9}, {16, 13}, {20, 17}};
  float far = 1e-6f;
  for (int i = 0; i < 42; ++i) f[i] = pts[i] - pts[i % 2];
  for (int i = 0; i < 21; ++i) far = fmaxf(far, hypotf(f[2 * i], f[2 * i + 1]));
  for (int i = 0; i < 42; ++i) f[i] /= far;
  for (int k = 0; k < 23; ++k) {
    const int a = kPairs[k][0], b = kPairs[k][1];
    f[42 + k] = hypotf(f[2 * a] - f[2 * b], f[2 * a + 1] - f[2 * b + 1]);
  }
}

//This is used to run the letter model on the features we generated
int Letter(const float* pts, bool new_hand, float* conf) {
  static float prob[kLabelCount];
  float f[65];
  Features(pts, f);
  TfLiteTensor* in = letters->input(0);
  for (int i = 0; i < 65; ++i) in->data.int8[i] = constrain(lroundf(f[i] / in->params.scale) + in->params.zero_point, -128, 127);
  letters->Invoke();
  const TfLiteTensor* out = letters->output(0);
  int best = 0;
  for (int i = 0; i < kLabelCount; ++i) {
    const float p = (out->data.int8[i] - out->params.zero_point) * out->params.scale;
    prob[i] = new_hand ? p : prob[i] + kLetterSmoothing * (p - prob[i]);
    if (prob[i] > prob[best]) best = i;
  }
  *conf = prob[best];
  return best;
}

//Setup hardware and model
void setup() {
  Serial.begin(115200);
  delay(1500);
  static tflite::MicroMutableOpResolver<24> ops;
  ops.AddConv2D(); ops.AddDepthwiseConv2D(); ops.AddAdd(); ops.AddPad(); ops.AddReshape(); ops.AddFullyConnected();
  ops.AddMean(); ops.AddRelu(); ops.AddRelu6(); ops.AddSoftmax(); ops.AddQuantize(); ops.AddDequantize(); ops.AddMul();
  ops.AddShape(); ops.AddStridedSlice(); ops.AddPack(); ops.AddConcatenation(); ops.AddAveragePool2D();
  ops.AddResizeNearestNeighbor();
  kp = Load(kKpModel, 4 << 20, MALLOC_CAP_SPIRAM, ops);
  letters = Load(kLetterModel, 32 << 10, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT, ops);
  const TfLiteTensor* in = kp->input(0);
  for (int v = 0; v < 256; ++v) to_input[v] = constrain(lroundf(v / 255.0f / in->params.scale) + in->params.zero_point, -128, 127);
  view = (uint8_t*)heap_caps_calloc(N * N * 3, 1, MALLOC_CAP_SPIRAM);
  seen = (uint8_t*)heap_caps_calloc(N * N * 3, 1, MALLOC_CAP_SPIRAM);
  result_lock = xSemaphoreCreateMutex();  

  camera_config_t c = {};
  c.pin_pwdn = -1; c.pin_reset = -1; c.pin_xclk = 10; c.pin_sccb_sda = 40; c.pin_sccb_scl = 39;
  c.pin_d7 = 48; c.pin_d6 = 11; c.pin_d5 = 12; c.pin_d4 = 14; c.pin_d3 = 16; c.pin_d2 = 18; c.pin_d1 = 17; c.pin_d0 = 15;
  c.pin_vsync = 38; c.pin_href = 47; c.pin_pclk = 13;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_VGA;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (esp_camera_init(&c) != ESP_OK) Fail("Camera init failed");

  WiFi.softAP("ASL-Camera", "asl-camera-635");
  httpd_handle_t server;
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.stack_size = 8192;
  config.core_id = 0;
  httpd_start(&server, &config);
  httpd_uri_t frame = {"/frame", HTTP_GET, FrameHandler, nullptr};
  httpd_register_uri_handler(server, &frame);
  Serial.printf("Ready, keypoint arena %u KB\n", (unsigned)(kp->arena_used_bytes() / 1024));
}

//Main loop for the program
void loop() {
  static bool tracking = false;
  static float bx, by, bl;

  
  int8_t* in = kp->input(0)->data.int8;
  //Get a frame from the camera
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {delay(10); return; }
  const float side = fb->height;
  //If we haven't seen a hand yet, we are going to use the full frame
  if (!tracking) { bx = by = side / 2; bl = side; }
  Crop(fb, bx, by, bl, N, [in](int i, uint8_t r, uint8_t g, uint8_t b) {
    view[i * 3] = b; view[i * 3 + 1] = g; view[i * 3 + 2] = r;
    in[i * 3] = to_input[r]; in[i * 3 + 1] = to_input[g]; in[i * 3 + 2] = to_input[b];
  });
  esp_camera_fb_return(fb);

  const uint32_t start = millis();
  kp->Invoke();
  float pts[42], conf;
  const float hand = Decode(kp->output(0), pts);
  const bool new_hand = !tracking;
  int letter = -1;
  tracking = hand >= kMinConfidence;
  if (!tracking) {
    memset(pts, 0, sizeof(pts));
    conf = hand;
  } else {

    letter = Letter(pts, new_hand, &conf);
    float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
    for (int j = 0; j < 42; ++j) {
      const float v = (j % 2 ? by : bx) - bl / 2 + pts[j] * bl;
      lo[j % 2] = fminf(lo[j % 2], v); hi[j % 2] = fmaxf(hi[j % 2], v);
    }
    const float l = constrain(fmaxf(hi[0] - lo[0], hi[1] - lo[1]) * kCropScale, 0.35f * side, side);
    const float a = new_hand ? 1.0f : kBoxSmoothing;
    bx += a * ((lo[0] + hi[0]) / 2 - bx);
    by += a * ((lo[1] + hi[1]) / 2 - by);
    bl += a * (l - bl);
  }
  const uint32_t took = millis() - start;
  Serial.printf("%s (%.2f)  hand %.3f  %lu ms\n", letter >= 0 ? kLabels[letter] : "-", conf, hand, (unsigned long)took);

  xSemaphoreTake(result_lock, portMAX_DELAY);
  std::swap(view, seen);
  memcpy(points, pts, sizeof(pts));
  label = letter; confidence = conf; ms = took;
  xSemaphoreGive(result_lock);
}
