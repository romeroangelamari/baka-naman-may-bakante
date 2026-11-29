// esp32/bakante_cam/bakante_cam.ino
// ESP32-CAM (AI-Thinker board): takes one JPEG per minute and sends it to the receiver,
// which counts the people with YOLO26n and keeps only the number.
// Arduino IDE: Boards Manager -> "esp32" by Espressif; Board: "AI Thinker ESP32-CAM";
// Tools -> PSRAM: Enabled. Fill in the five settings below, then upload.
#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>

// ---------- settings ----------
const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_URL    = "http://192.168.1.50:8000/upload/L1";   // receiver computer's IP and this room's space_id
const char* TOKEN         = "the-same-text-as-LIVE_TOKEN";
const unsigned long EVERY_MS = 60UL * 1000UL;                       // one picture per minute, as in the study

// ---------- AI-Thinker ESP32-CAM pins ----------
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.printf("\nConnected, IP %s\n", WiFi.localIP().toString().c_str());
}

void setup() {
  Serial.begin(115200);
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = psramFound() ? FRAMESIZE_UXGA : FRAMESIZE_SVGA;    // 1600x1200 with PSRAM, else 800x600
  c.jpeg_quality = 12;                                              // 10-15: good detail, small file
  c.fb_count = psramFound() ? 2 : 1;
  c.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;                                 // always send the newest picture
  if (esp_camera_init(&c) != ESP_OK) {
    Serial.println("Camera init failed: check the board type and PSRAM setting, then restart.");
    delay(5000); ESP.restart();
  }
  connectWifi();
}

void loop() {
  static unsigned long last = 0;
  if (last != 0 && millis() - last < EVERY_MS) { delay(200); return; }
  last = millis();
  if (WiFi.status() != WL_CONNECTED) connectWifi();

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { Serial.println("Capture failed"); return; }
  HTTPClient http;
  http.begin(SERVER_URL);
  http.setTimeout(20000);
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Token", TOKEN);
  int code = http.POST(fb->buf, fb->len);
  Serial.printf("Sent %u bytes -> HTTP %d %s\n", fb->len, code, code > 0 ? http.getString().c_str() : "");
  http.end();
  esp_camera_fb_return(fb);                                         // the picture is not kept on the camera either
}
