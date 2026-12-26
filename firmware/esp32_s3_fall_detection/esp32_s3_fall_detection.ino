/*
 * =====================================================================================
 * ESP32-S3 SMART FALL DETECTION & SOS SYSTEM (50 Hz TinyML + ESP-NOW + GPS + SHT40 + INA219)
 * =====================================================================================
 *
 * SƠ ĐỒ PHẦN CỨNG (GPIO):
 *   1. BMI160 (SPI - FSPI):
 *        - PIN_SCK        = 16
 *        - PIN_MISO       = 8
 *        - PIN_MOSI       = 17
 *        - BMI160_CS      = 18
 *   2. SHT40 + INA219 (I2C):
 *        - I2C_SDA        = 5
 *        - I2C_SCL        = 4
 *   3. GPS (UART1 - chỉ cần chân RX để tránh trùng GPIO 14 của còi):
 *        - GPS_RX         = 13   (nối vào chân TX của module GPS)
 *        - GPS_TX         = -1   (không dùng vì GPIO 14 dành cho còi)
 *   4. Còi báo động (Buzzer):
 *        - PIN_BUZZER     = 14
 *   5. 2 Nút nhấn (nối GND, dùng INPUT_PULLUP nội):
 *        - PIN_BTN_SOS    = 9    (Nhấn giữ >= 1.5s: Bật / Tắt báo động khẩn cấp SOS)
 *        - PIN_BTN_CANCEL = 10   (Nhấn để tắt báo động giả do AI báo nhầm -> về bình thường)
 *
 * MÔ HÌNH AI:
 *   - Header: model_50hz.h (FallNet_Tiny_50Hz INT8 Quantized, 2.322 tham số, ~14.5 KB)
 *   - 50 Hz, cửa sổ 128 mẫu (2.56s), đơn vị m/s^2 & rad/s, áp dụng MOUNT_FLIP_X = 1.
 *
 * TRUYỀN TIN ESP-NOW:
 *   - Gửi về ESP8266 Receiver MAC: C8:2B:96:1F:14:15 (WiFi Channel 1).
 *   - Gửi ngay khi: Phát hiện té ngã / Bật SOS / Tắt báo động giả / Tắt SOS,
 *     và gửi heartbeat định kỳ mỗi 10s (kèm nhiệt độ, độ ẩm, GPS, % pin).
 * =====================================================================================
 */

#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include <HardwareSerial.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_timer.h>

#include <TinyGPSPlus.h>
#include "Adafruit_SHT4x.h"
#include <Adafruit_INA219.h>

// Thư viện TensorFlow Lite for Microcontrollers (TensorFlowLite_ESP32)
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Mô hình mới nhất FallNet_Tiny_50Hz (INT8)
#include "model_50hz.h"

// ==================== CẤU HÌNH NODE & ESP-NOW ====================
#define NODE_ID              1
// Địa chỉ MAC phần cứng của ESP8266 Receiver
uint8_t receiverMacAddress[] = {0xD8, 0xBF, 0xC0, 0xFA, 0x76, 0xA8};

#define ESPNOW_CHANNEL       1
#define HEARTBEAT_MS         10000UL   // Gửi gói trạng thái định kỳ mỗi 10 giây
#define ALARM_RESEND_MS      3000UL    // Khi đang báo động (Fall/SOS), gửi lặp mỗi 3 giây

// ==================== CẤU HÌNH GPIO ====================
// BMI160 (SPI)
#define PIN_SCK              16
#define PIN_MISO             8
#define PIN_MOSI             17
#define BMI160_CS            18
#define BMI_SPI_HZ           5000000UL

// SHT40 & INA219 (I2C)
#define I2C_SDA              5
#define I2C_SCL              4

// GPS (UART1) — Lưu ý: GPIO 14 dùng cho còi nên GPS_TX đặt -1 (chỉ cần nhận RX từ GPS)
#define GPS_RX               13
#define GPS_TX               -1
#define GPS_BAUD             9600

// Còi & 2 nút nhấn nối GND
#define PIN_BUZZER           14
#define BUZZER_VOLUME_PCT    12        // Độ to còi (1..50%): 5-12 = nhỏ dịu tai, 50 = to nhất
#define BUZZER_PWM_RES       8         // 8-bit PWM (0..255)
#define PIN_BTN_SOS          9         // Button 1: Nhấn giữ để Bật / Tắt SOS khẩn cấp
#define PIN_BTN_CANCEL       10        // Button 2: Nhấn để tắt báo động giả (đổi số này nếu cắm chân khác)

#define BTN_PRESS_DEBOUNCE_MS   15UL   // Bắt phím cực nhạy (15 ms)
#define BTN_RELEASE_DEBOUNCE_MS 120UL  // Chống nhấp nháy nhả phím khi đang giữ tay (120 ms)
#define BTN_CANCEL_LOCKOUT_US   250000LL // Chống dội ngắt cứng cho nút Cancel (250 ms)
#define BTN_SOS_HOLD_MS         800UL  // Nhấn giữ 0.8 giây để bật/tắt SOS
#define BOOT_GRACE_MS           4000UL // 4 giây đầu sau bật nguồn bỏ qua AI (tránh rung khi cắm USB)

// ==================== CẤU HÌNH PIN (INA219) ====================
#define BATT_CELLS           2         // 1 = Pin Li-ion/LiPo 1S (3.3V..4.2V); đổi thành 2 nếu dùng 2S
#define SENSOR_INTERVAL_MS   2000UL    // Đọc SHT40 + INA219 mỗi 2 giây
#define BATT_HYST_PCT        4         // Độ trễ 4% tránh báo nhầm khi sụt áp tức thời
#define BATT_CONFIRM_COUNT   3         // Cần 3 lần đọc liên tiếp (6s) dưới mốc mới mới kêu báo

// ==================== CẤU HÌNH AI & BÁO ĐỘNG ====================
#define SAMPLE_HZ            MODEL_50HZ_SAMPLE_HZ     // 50 Hz
#define WINDOW_SIZE          MODEL_50HZ_WINDOW_SIZE   // 128 mẫu (2.56 giây)
#define NUM_FEATURES         MODEL_50HZ_NUM_FEATURES  // 6 kênh [ax, ay, az, gx, gy, gz]
#define INFERENCE_STEP       10                       // Suy luận mỗi 10 mẫu (200 ms)

#define FALL_PROB_THRESHOLD  0.60f     // 0.60f + 2 nhịp liên tiếp -> 0/921 báo ảo trên 7 file ADL
#define CONSECUTIVE_HITS     2         // 2 nhịp liên tiếp (400 ms) vượt ngưỡng mới kích báo ngã
#define FALL_COOLDOWN_MS     5000UL    // Khoảng nghỉ chống báo lại ngay sau khi nhấn nút 2 hủy báo động
#define MIN_WAKE_ACC_MS2     14.0f     // ~1.43g (tiết kiệm CPU khi đứng/nằm hoàn toàn yên)

static const float ACC_LSB      = 2048.0f;         // ±16 g
static const float GYR_LSB      = 16.384f;         // ±2000 dps
static const float G_TO_MS2     = 9.80665f;
static const float DEG_TO_RAD_F = 0.01745329252f;

// ==================== CẤU TRÚC GÓI TIN ESP-NOW (BẮT BUỘC KHỚP ESP8266) ====================
enum AlertStatus : uint8_t {
  STATUS_NORMAL        = 0,  // Bình thường / Heartbeat / Đã tắt SOS
  STATUS_FALL_DETECTED = 1,  // AI phát hiện té ngã
  STATUS_SOS_EMERGENCY = 2,  // Người dùng kích hoạt SOS khẩn cấp
  STATUS_FALSE_ALARM   = 3   // Người dùng nhấn Button 2 hủy báo động giả
};

typedef struct __attribute__((packed)) struct_message {
  uint8_t  node_id;        // ID thiết bị
  uint8_t  status;         // AlertStatus (0..3)
  uint8_t  battery_pct;    // Phần trăm pin (0..100%)
  uint8_t  gps_valid;      // 1 = có GPS fix, 0 = chưa có
  uint8_t  satellites;     // Số vệ tinh GPS
  float    fall_prob;      // Xác suất té ngã của AI (0.0..1.0)
  float    temperature;    // Nhiệt độ SHT40 (°C)
  float    humidity;       // Độ ẩm SHT40 (%)
  float    battery_v;      // Điện áp pin INA219 (V)
  double   latitude;       // Vĩ độ
  double   longitude;      // Kinh độ
  uint32_t counter;        // Số thứ tự gói tin
} struct_message;

// ==================== ĐỐI TƯỢNG PHẦN CỨNG ====================
SPIClass spi(FSPI);
HardwareSerial GPS_Serial(1);
TinyGPSPlus gps;
Adafruit_SHT4x sht4 = Adafruit_SHT4x();
Adafruit_INA219 ina219;

static bool imuOK    = false;
static bool shtOK    = false;
static bool inaOK    = false;
static bool espNowOK = false;

static struct_message txData;
static esp_now_peer_info_t peerInfo;
static uint32_t packetCounter = 0;

// ==================== DỮ LIỆU CẢM BIẾN & PIN ====================
static float curTempC     = NAN;
static float curHumPct    = NAN;
static float curBattV     = 0.0f;
static float emaBattV     = 0.0f;
static uint8_t curBattPct = 100;

// Nấc pin: 4 (100% / >=90%), 3 (>=75%), 2 (>=50%), 1 (>=25%), 0 (<25% pin yếu)
static int8_t  lastBattTier       = -1;
static int8_t  pendingLowerTier   = -1;
static uint8_t lowerTierStreak    = 0;

// ==================== BỘ ĐỆM AI & TFLITE MICRO ====================
static float ringBuf[WINDOW_SIZE][NUM_FEATURES];
static int ringHead = 0;
static int totalSamplesCollected = 0;
static int stepCounter = 0;
static int consecutiveFallHits = 0;
static float lastFallProb = 0.0f;

constexpr int kTensorArenaSize = 32 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

static const tflite::Model *tflite_model = nullptr;
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *model_input = nullptr;
static TfLiteTensor *model_output = nullptr;

// ==================== TRẠNG THÁI BÁO ĐỘNG & CÒI NON-BLOCKING ====================
enum AlarmMode : uint8_t {
  ALARM_NONE = 0,
  ALARM_FALL = 1,
  ALARM_SOS  = 2
};

static AlarmMode alarmMode       = ALARM_NONE;
static unsigned long alarmStartMs = 0;
static unsigned long lastAlarmSendMs = 0;
static unsigned long fallCooldownUntil = 0;

// Bộ phát chuỗi tiếng tít báo pin (non-blocking)
static uint8_t  beepRemaining = 0;
static bool     beepPhaseOn   = false;
static unsigned long beepNextMs = 0;
static uint16_t beepOnDurMs   = 120;
static uint16_t beepOffDurMs  = 140;
static uint16_t beepFreqHz    = 2000;

// Trạng thái còi cho chế độ FALL / SOS
static bool alarmBeepOn = false;
static unsigned long alarmBeepNextMs = 0;

// ==================== TRẠNG THÁI 2 NÚT NHẤN (NGẮT PHẦN CỨNG + CHỐNG DỘI) ====================
static volatile bool    btnCancelIrq     = false;
static volatile int64_t btnCancelLastUs  = 0;

static volatile bool    btnSosIrq        = false;
static bool             btnSosActive     = false;
static unsigned long    btnSosPressedMs  = 0;
static unsigned long    btnSosHighSince  = 0;
static bool             btnSosHoldDone   = false;

void IRAM_ATTR isrBtnCancel() {
  int64_t nowUs = esp_timer_get_time();
  if (nowUs - btnCancelLastUs >= BTN_CANCEL_LOCKOUT_US) {
    btnCancelLastUs = nowUs;
    btnCancelIrq = true;
  }
}

void IRAM_ATTR isrBtnSos() {
  btnSosIrq = true;
}

// ==================== ĐIỀU KHIỂN CÒI (GPIO 14 - PWM CHỈNH ÂM LƯỢNG) ====================
static uint16_t curBuzzerFreq = 1500;

static inline void buzzerDriveOn(uint16_t freqHz) {
  if (freqHz != curBuzzerFreq) {
    ledcChangeFrequency(PIN_BUZZER, freqHz, BUZZER_PWM_RES);
    curBuzzerFreq = freqHz;
  }
  uint32_t duty = (uint32_t)constrain(BUZZER_VOLUME_PCT, 1, 50) * 255UL / 100UL;
  if (duty == 0) duty = 1;
  ledcWrite(PIN_BUZZER, duty);
}

static inline void buzzerDriveOff() {
  ledcWrite(PIN_BUZZER, 0);
}

// Xếp lịch kêu N tiếng tít báo pin (chỉ kêu khi không có báo động FALL/SOS ưu tiên cao hơn)
static void startBatteryBeeps(uint8_t count, uint16_t onMs = 110, uint16_t offMs = 140, uint16_t freq = 1500) {
  if (count == 0 || alarmMode != ALARM_NONE) return;
  beepRemaining = count;
  beepOnDurMs   = onMs;
  beepOffDurMs  = offMs;
  beepFreqHz    = freq;
  beepPhaseOn   = true;
  buzzerDriveOn(beepFreqHz);
  beepNextMs    = millis() + beepOnDurMs;
}

static void updateBuzzer() {
  unsigned long now = millis();

  // Ưu tiên 1: SOS khẩn cấp -> tít-tít liên tục nhanh (150ms ON / 150ms OFF)
  if (alarmMode == ALARM_SOS) {
    beepRemaining = 0;
    if (now >= alarmBeepNextMs) {
      alarmBeepOn = !alarmBeepOn;
      if (alarmBeepOn) {
        buzzerDriveOn(2800);
        alarmBeepNextMs = now + 150;
      } else {
        buzzerDriveOff();
        alarmBeepNextMs = now + 150;
      }
    }
    return;
  }

  // Ưu tiên 2: Báo động té ngã -> kêu liên tục (300ms ON / 200ms OFF) CHỈ TẮT KHI NHẤN BUTTON 2 (GPIO 10)
  if (alarmMode == ALARM_FALL) {
    beepRemaining = 0;
    if (now >= alarmBeepNextMs) {
      alarmBeepOn = !alarmBeepOn;
      if (alarmBeepOn) {
        buzzerDriveOn(2500);
        alarmBeepNextMs = now + 300;
      } else {
        buzzerDriveOff();
        alarmBeepNextMs = now + 200;
      }
    }
    return;
  }

  // Ưu tiên 3: Chuỗi tiếng tít báo nấc pin
  if (beepRemaining > 0) {
    if (now >= beepNextMs) {
      if (beepPhaseOn) {
        buzzerDriveOff();
        beepPhaseOn = false;
        beepRemaining--;
        if (beepRemaining > 0) {
          beepNextMs = now + beepOffDurMs;
        }
      } else {
        buzzerDriveOn(beepFreqHz);
        beepPhaseOn = true;
        beepNextMs = now + beepOnDurMs;
      }
    }
  }
}

// ==================== QUY ĐỔI ĐIỆN ÁP PIN -> % & NẤC KÊU CÒI ====================
// Đường cong xả thực tế của pin Li-ion / LiPo (theo từng cell)
static uint8_t voltageToPercent(float totalV) {
  float v = totalV / (float)BATT_CELLS;
  if (v >= 4.18f) return 100;
  if (v <= 3.30f) return 0;

  // Bảng nội suy tuyến tính từng đoạn (Li-ion/LiPo tiêu chuẩn)
  static const float vPts[] = {3.30f, 3.55f, 3.68f, 3.75f, 3.82f, 3.92f, 4.02f, 4.12f, 4.18f};
  static const float pPts[] = {  0.0f, 10.0f, 25.0f, 40.0f, 50.0f, 70.0f, 80.0f, 95.0f, 100.0f};
  const int N = sizeof(vPts) / sizeof(vPts[0]);

  for (int i = 0; i < N - 1; i++) {
    if (v <= vPts[i + 1]) {
      float ratio = (v - vPts[i]) / (vPts[i + 1] - vPts[i]);
      float pct = pPts[i] + ratio * (pPts[i + 1] - pPts[i]);
      return (uint8_t)constrain((int)lroundf(pct), 0, 100);
    }
  }
  return 100;
}

// Quy đổi % pin sang nấc (tier) báo qua còi:
//   - Tier 4: >= 90% (mốc ~100%) -> 4 tiếng tít
//   - Tier 3: >= 75% (mốc >75%)  -> 3 tiếng tít
//   - Tier 2: >= 50% (mốc >50%)  -> 2 tiếng tít
//   - Tier 1: >= 25% (mốc >25%)  -> 1 tiếng tít
//   - Tier 0: <  25% (pin yếu)   -> 5 tiếng tít nhanh cảnh báo sắp hết pin
static int8_t percentToTier(uint8_t pct) {
  if (pct >= 90) return 4;
  if (pct >= 75) return 3;
  if (pct >= 50) return 2;
  if (pct >= 25) return 1;
  return 0;
}

static void announceBatteryTier(int8_t tier, const char *reason) {
  Serial.printf("[BATTERY] %s | V=%.2fV (%u%%) -> Tier %d\n", reason, curBattV, curBattPct, tier);
  if (tier >= 1 && tier <= 4) {
    startBatteryBeeps((uint8_t)tier, 110, 140, 1500);
  } else {
    // Dưới 25%: kêu 5 tiếng ngắn nhanh cảnh báo pin yếu
    startBatteryBeeps(5, 80, 80, 2200);
  }
}

static void updateSensorsAndBattery(bool isBoot) {
  // 1. Đọc SHT40 (Nhiệt độ & Độ ẩm)
  if (shtOK) {
    sensors_event_t humidity, temp;
    if (sht4.getEvent(&humidity, &temp)) {
      curTempC  = temp.temperature;
      curHumPct = humidity.relative_humidity;
    }
  }

  // 2. Đọc INA219 (Điện áp pin)
  if (!inaOK) return;

  if (isBoot) {
    // Lấy trung bình 5 lần đo lúc khởi động để điện áp thật ổn định
    float sumV = 0.0f;
    for (int i = 0; i < 5; i++) {
      sumV += ina219.getBusVoltage_V();
      delay(10);
    }
    emaBattV   = sumV / 5.0f;
    curBattV   = emaBattV;
    curBattPct = voltageToPercent(curBattV);
    lastBattTier = percentToTier(curBattPct);
    announceBatteryTier(lastBattTier, "KHOI DONG");
    return;
  }

  float rawV = ina219.getBusVoltage_V();
  // Lọc mượt EMA chống sụt áp thoáng qua khi phát WiFi / kêu còi
  emaBattV   = 0.80f * emaBattV + 0.20f * rawV;
  curBattV   = emaBattV;
  curBattPct = voltageToPercent(curBattV);

  // Kiểm tra tụt xuống mốc thấp hơn (có hysteresis BATT_HYST_PCT)
  // Các ngưỡng hạ mốc tương ứng với tier 4->3 (86%), 3->2 (71%), 2->1 (46%), 1->0 (21%)
  static const uint8_t dropThreshold[5] = {0, 25 - BATT_HYST_PCT, 50 - BATT_HYST_PCT,
                                           75 - BATT_HYST_PCT, 90 - BATT_HYST_PCT};
  int8_t candidateTier = lastBattTier;
  while (candidateTier > 0 && curBattPct < dropThreshold[candidateTier]) {
    candidateTier--;
  }

  if (candidateTier < lastBattTier) {
    if (candidateTier == pendingLowerTier) {
      lowerTierStreak++;
    } else {
      pendingLowerTier = candidateTier;
      lowerTierStreak = 1;
    }
    if (lowerTierStreak >= BATT_CONFIRM_COUNT) {
      lastBattTier = candidateTier;
      pendingLowerTier = -1;
      lowerTierStreak = 0;
      announceBatteryTier(lastBattTier, "CHAM MOC PIN MOI");
    }
  } else {
    pendingLowerTier = -1;
    lowerTierStreak = 0;
    // Nếu người dùng cắm sạc khiến pin tăng vượt hẳn lên mốc cao hơn (+5% hysteresis) -> cập nhật lại tier
    int8_t upTier = percentToTier(curBattPct > 5 ? curBattPct - 5 : 0);
    if (upTier > lastBattTier) {
      lastBattTier = upTier;
    }
  }
}

// ==================== ESP-NOW GỬI DỮ LIỆU ====================
// Callback chuẩn ESP32 Arduino Core v3.0+
void OnDataSent(const wifi_tx_info_t *info, esp_now_send_status_t status) {
  Serial.printf("[ESP-NOW] Gui goi #%lu: %s\n",
                (unsigned long)packetCounter,
                status == ESP_NOW_SEND_SUCCESS ? "THANH CONG (ACK)" : "THAT BAI");
}

static bool initEspNow() {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();

  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);

  if (esp_now_init() != ESP_OK) {
    Serial.println("[ESP-NOW] Khoi tao that bai!");
    return false;
  }

  esp_now_register_send_cb(OnDataSent);

  memset(&peerInfo, 0, sizeof(peerInfo));
  memcpy(peerInfo.peer_addr, receiverMacAddress, 6);
  peerInfo.channel = 0;  // Dùng kênh hiện tại (Channel 1)
  peerInfo.encrypt = false;

  if (esp_now_add_peer(&peerInfo) != ESP_OK) {
    Serial.println("[ESP-NOW] Them peer ESP8266 that bai!");
    return false;
  }

  uint8_t ch = 0;
  wifi_second_chan_t second;
  esp_wifi_get_channel(&ch, &second);
  Serial.printf("[ESP-NOW] San sang (Node %d, Kenh %d, sizeof=%u bytes)\n",
                NODE_ID, ch, (unsigned)sizeof(struct_message));
  return true;
}

static void sendEspNowPacket(AlertStatus st, float fallProb) {
  if (!espNowOK) return;

  txData.node_id     = NODE_ID;
  txData.status      = (uint8_t)st;
  txData.battery_pct = curBattPct;
  txData.gps_valid   = gps.location.isValid() ? 1 : 0;
  txData.satellites  = gps.satellites.isValid() ? (uint8_t)min((uint32_t)255, (uint32_t)gps.satellites.value()) : 0;
  txData.fall_prob   = fallProb;
  txData.temperature = isnan(curTempC) ? -999.0f : curTempC;
  txData.humidity    = isnan(curHumPct) ? -1.0f : curHumPct;
  txData.battery_v   = curBattV;
  txData.latitude    = gps.location.isValid() ? gps.location.lat() : 0.0;
  txData.longitude   = gps.location.isValid() ? gps.location.lng() : 0.0;
  txData.counter     = ++packetCounter;

  esp_err_t res = esp_now_send(receiverMacAddress, (const uint8_t *)&txData, sizeof(txData));
  if (res != ESP_OK) {
    Serial.printf("[ESP-NOW] Loi goi ham esp_now_send (err=%d)\n", (int)res);
  }
}

// ==================== XỬ LÝ 2 NÚT NHẤN (NGẮT CỨNG + GIỮ LÂU BỀN CHỐNG DỘI) ====================
static void handleButtons() {
  unsigned long now = millis();

  // ----- BUTTON 1 (GPIO 9): Nhấn giữ >= 0.8s để Bật / Tắt SOS khẩn cấp -----
  bool sosLow = (digitalRead(PIN_BTN_SOS) == LOW);
  if (btnSosIrq) {
    btnSosIrq = false;
    if (!btnSosActive && sosLow) {
      btnSosActive    = true;
      btnSosPressedMs = now;
      btnSosHighSince = 0;
      btnSosHoldDone  = false;
      Serial.printf("[BTN1 SOS] Dang giu GPIO %d (giu %.1fs de %s SOS)...\n",
                    PIN_BTN_SOS, BTN_SOS_HOLD_MS / 1000.0f,
                    alarmMode == ALARM_SOS ? "TAT" : "BAT");
    }
  }

  // Fallback nếu đang giữ LOW (trong trường hợp bỏ lỡ cạnh xuống)
  if (!btnSosActive && sosLow) {
    if (btnSosHighSince == 0) btnSosHighSince = now;
    if (now - btnSosHighSince >= BTN_PRESS_DEBOUNCE_MS) {
      btnSosActive    = true;
      btnSosPressedMs = now;
      btnSosHighSince = 0;
      btnSosHoldDone  = false;
      Serial.printf("[BTN1 SOS] Dang giu GPIO %d (giu %.1fs de %s SOS)...\n",
                    PIN_BTN_SOS, BTN_SOS_HOLD_MS / 1000.0f,
                    alarmMode == ALARM_SOS ? "TAT" : "BAT");
    }
  } else if (!btnSosActive && !sosLow) {
    btnSosHighSince = 0;
  }

  if (btnSosActive) {
    if (sosLow) {
      btnSosHighSince = 0; // Đang giữ chắc -> xóa bộ đếm nhả phím
      if (!btnSosHoldDone && (now - btnSosPressedMs >= BTN_SOS_HOLD_MS)) {
        btnSosHoldDone = true;
        if (alarmMode != ALARM_SOS) {
          alarmMode = ALARM_SOS;
          alarmStartMs = now;
          alarmBeepOn = true;
          buzzerDriveOn(2800);
          alarmBeepNextMs = now + 150;
          lastAlarmSendMs = now;
          Serial.println("\n>>> [SOS] DA KICH HOAT CANH BAO KHAN CAP (COI KEU LIEN TUC) <<<\n");
          sendEspNowPacket(STATUS_SOS_EMERGENCY, 1.0f);
        } else {
          alarmMode = ALARM_NONE;
          alarmBeepOn = false;
          buzzerDriveOff();
          startBatteryBeeps(1, 80, 80, 1200);
          Serial.println("\n>>> [SOS] DA TAT CANH BAO KHAN CAP -> TRO VE BINH THUONG <<<\n");
          sendEspNowPacket(STATUS_NORMAL, 0.0f);
        }
      }
    } else {
      // Chỉ coi là đã nhả nút nếu HIGH liên tục >= 120ms (miễn nhiễm dội phím lúc giữ!)
      if (btnSosHighSince == 0) btnSosHighSince = now;
      if (now - btnSosHighSince >= BTN_RELEASE_DEBOUNCE_MS) {
        if (!btnSosHoldDone) {
          Serial.println("[BTN1 SOS] Nhan ngan (chua du 0.8s de kich SOS).");
        }
        btnSosActive    = false;
        btnSosHoldDone  = false;
        btnSosHighSince = 0;
      }
    }
  }

  // ----- BUTTON 2 (GPIO 10): Ngắt phần cứng FALLING -> bắt cả cú bấm cực nhanh -----
  if (btnCancelIrq) {
    btnCancelIrq = false;
    if (alarmMode == ALARM_FALL) {
      alarmMode = ALARM_NONE;
      alarmBeepOn = false;
      buzzerDriveOff();
      consecutiveFallHits = 0;
      lastFallProb = 0.0f;
      fallCooldownUntil = now + FALL_COOLDOWN_MS;
      startBatteryBeeps(1, 80, 80, 1200);
      Serial.println("\n>>> [CANCEL] DA TAT BAO DONG GIA! DUA TRANG THAI VE BINH THUONG <<<\n");
      sendEspNowPacket(STATUS_FALSE_ALARM, 0.0f);
    } else if (alarmMode == ALARM_SOS) {
      Serial.printf("[BTN2 CANCEL] Dang o che do SOS - hay giu Nut 1 (GPIO %d) de tat SOS.\n", PIN_BTN_SOS);
    } else {
      Serial.printf("[BTN2 CANCEL] Da nhan GPIO %d (he thong dang binh thuong).\n", PIN_BTN_CANCEL);
      startBatteryBeeps(1, 50, 50, 1200);
    }
  }
}

// ==================== TRÌNH ĐIỀU KHIỂN BMI160 SPI ====================
static void bmiWrite(uint8_t reg, uint8_t val) {
  spi.beginTransaction(SPISettings(BMI_SPI_HZ, MSBFIRST, SPI_MODE0));
  digitalWrite(BMI160_CS, LOW);
  spi.transfer(reg & 0x7F);
  spi.transfer(val);
  digitalWrite(BMI160_CS, HIGH);
  spi.endTransaction();
}

static uint8_t bmiRead(uint8_t reg) {
  spi.beginTransaction(SPISettings(BMI_SPI_HZ, MSBFIRST, SPI_MODE0));
  digitalWrite(BMI160_CS, LOW);
  spi.transfer(reg | 0x80);
  uint8_t v = spi.transfer(0x00);
  digitalWrite(BMI160_CS, HIGH);
  spi.endTransaction();
  return v;
}

static void bmiBurst(uint8_t reg, uint8_t *buf, uint16_t len) {
  spi.beginTransaction(SPISettings(BMI_SPI_HZ, MSBFIRST, SPI_MODE0));
  digitalWrite(BMI160_CS, LOW);
  spi.transfer(reg | 0x80);
  for (uint16_t i = 0; i < len; i++) buf[i] = spi.transfer(0x00);
  digitalWrite(BMI160_CS, HIGH);
  spi.endTransaction();
}

static uint16_t bmiFifoLen() {
  uint8_t b[2];
  bmiBurst(0x22, b, 2);
  return ((b[1] & 0x07) << 8) | b[0];
}

static bool bmi160Init() {
  bmiWrite(0x7E, 0xB6); delay(100);   // Soft reset
  bmiRead(0x7F);        delay(10);    // Dummy read -> chuyển sang SPI
  uint8_t id = bmiRead(0x00);
  Serial.printf("[BMI160] Chip ID = 0x%02X (Ky vong: 0xD1)\n", id);
  if (id != 0xD1) return false;

  bmiWrite(0x7E, 0x11); delay(10);    // Accel normal mode
  bmiWrite(0x7E, 0x15); delay(80);    // Gyro normal mode

  // ODR = 50 Hz (0x07) + Normal filter (0x20) -> 0x27
  bmiWrite(0x40, 0x27);               // ACC_CONF: 50 Hz
  bmiWrite(0x41, 0x0C);               // ACC_RANGE: ±16g (2048 LSB/g)
  bmiWrite(0x42, 0x27);               // GYR_CONF: 50 Hz
  bmiWrite(0x43, 0x00);               // GYR_RANGE: ±2000 dps (16.384 LSB/dps)

  bmiWrite(0x7E, 0xB0); delay(5);     // Flush FIFO
  bmiWrite(0x47, 0xC0);               // FIFO: Accel + Gyro, Headerless (12 bytes/frame)
  delay(20);
  return true;
}

// ==================== KHỞI TẠO TENSORFLOW LITE MICRO ====================
static bool initTFLite() {
  tflite_model = tflite::GetModel(model_50hz_tflite);
  if (tflite_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[TFLM] Schema version khong khop!");
    return false;
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      tflite_model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[TFLM] AllocateTensors() that bai! Hay tang kTensorArenaSize.");
    return false;
  }

  model_input  = interpreter->input(0);
  model_output = interpreter->output(0);
  Serial.printf("[TFLM] FallNet_Tiny_50Hz INT8 san sang (%u bytes). Input: [%d, %d, %d]\n",
                model_50hz_tflite_len,
                model_input->dims->data[0],
                model_input->dims->data[1],
                model_input->dims->data[2]);
  return true;
}

// ==================== KÍCH HOẠT CẢNH BÁO TÉ NGÃ ====================
static void triggerFallAlarm(float fallProb, float maxAcc) {
  unsigned long now = millis();
  if (alarmMode != ALARM_NONE || now < fallCooldownUntil) return;

  alarmMode       = ALARM_FALL;
  alarmStartMs    = now;
  lastAlarmSendMs = now;
  lastFallProb    = fallProb;
  consecutiveFallHits = 0;

  alarmBeepOn = true;
  buzzerDriveOn(2500);
  alarmBeepNextMs = now + 300;

  Serial.println("\n*****************************************************");
  Serial.printf(">>> [CANH BAO] PHAT HIEN TE NGA! P(Fall)=%.1f%% | Max|a|=%.1f m/s2 <<<\n",
                fallProb * 100.0f, maxAcc);
  Serial.println(">>> Dang gui ESP-NOW (GPS + Nhiet do + Pin). Nhan Button 2 de huy neu bao gia! <<<");
  Serial.println("*****************************************************\n");

  sendEspNowPacket(STATUS_FALL_DETECTED, fallProb);
}

// ==================== SUY LUẬN AI (INFERENCE) ====================
static void runInference() {
  // Không chạy lại cảnh báo té ngã nếu đang trong báo động hoặc cooldown
  if (alarmMode != ALARM_NONE || millis() < fallCooldownUntil) {
    consecutiveFallHits = 0;
    return;
  }

  float maxAcc = 0.0f;
  for (int i = 0; i < WINDOW_SIZE; i++) {
    int idx = (ringHead + i) % WINDOW_SIZE;
    float ax = ringBuf[idx][0], ay = ringBuf[idx][1], az = ringBuf[idx][2];
    float mag = sqrtf(ax * ax + ay * ay + az * az);
    if (mag > maxAcc) maxAcc = mag;
  }

  if (maxAcc < MIN_WAKE_ACC_MS2) {
    consecutiveFallHits = 0;
    return;
  }

  for (int i = 0; i < WINDOW_SIZE; i++) {
    int idx = (ringHead + i) % WINDOW_SIZE;
    for (int f = 0; f < NUM_FEATURES; f++) {
      model_input->data.f[i * NUM_FEATURES + f] =
          (ringBuf[idx][f] - MODEL_50HZ_SCALER_MEAN[f]) / MODEL_50HZ_SCALER_STD[f];
    }
  }

  unsigned long tStart = micros();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("[TFLM] Invoke that bai!");
    return;
  }
  unsigned long tElapsed = micros() - tStart;

  float probFall    = model_output->data.f[0];
  float probNonFall = model_output->data.f[1];

  Serial.printf("[AI 50Hz] %4lu us | P(Fall): %5.1f%% | P(Non-Fall): %5.1f%% | Max|a|: %5.1f m/s2\n",
                tElapsed, probFall * 100.0f, probNonFall * 100.0f, maxAcc);

  if (probFall >= FALL_PROB_THRESHOLD) {
    consecutiveFallHits++;
    if (consecutiveFallHits >= CONSECUTIVE_HITS) {
      triggerFallAlarm(probFall, maxAcc);
    }
  } else {
    consecutiveFallHits = 0;
  }
}

static void pushSample(float ax, float ay, float az, float gx, float gy, float gz) {
  ringBuf[ringHead][0] = ax;
  ringBuf[ringHead][1] = ay;
  ringBuf[ringHead][2] = az;
  ringBuf[ringHead][3] = gx;
  ringBuf[ringHead][4] = gy;
  ringBuf[ringHead][5] = gz;

  ringHead = (ringHead + 1) % WINDOW_SIZE;
  if (totalSamplesCollected < WINDOW_SIZE) totalSamplesCollected++;
  stepCounter++;

  if (totalSamplesCollected >= WINDOW_SIZE && stepCounter >= INFERENCE_STEP) {
    stepCounter = 0;
    runInference();
  }
}

// ==================== SETUP ====================
void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println("\n=== HE THONG PHAT HIEN TE NGA + SOS + ESP-NOW (ESP32-S3) ===");

  // 1. Còi PWM (chỉnh được độ to bằng BUZZER_VOLUME_PCT) & 2 nút nhấn nối GND
  ledcAttach(PIN_BUZZER, curBuzzerFreq, BUZZER_PWM_RES);
  buzzerDriveOff();
  pinMode(PIN_BTN_SOS, INPUT_PULLUP);
  pinMode(PIN_BTN_CANCEL, INPUT_PULLUP);

  // Đọc trạng thái nút nhấn lúc mới bật nguồn để chống tự kích SOS nếu GPIO đang LOW
  delay(20);
  bool sosBootLow    = (digitalRead(PIN_BTN_SOS) == LOW);
  bool cancelBootLow = (digitalRead(PIN_BTN_CANCEL) == LOW);
  Serial.printf("[BUTTON] Trang thai khoi dong -> SOS(GPIO%d)=%s | CANCEL(GPIO%d)=%s\n",
                PIN_BTN_SOS,    sosBootLow    ? "LOW" : "HIGH",
                PIN_BTN_CANCEL, cancelBootLow ? "LOW" : "HIGH");
  if (sosBootLow) {
    btnSosActive   = true;
    btnSosHoldDone = true; // Bỏ qua cho tới khi nhả lên HIGH
    Serial.println("[CANH BAO] GPIO 9 (Nut SOS) dang LOW luc bat nguon! Kiem tra lai day nut.");
  }

  // Gắn ngắt phần cứng FALLING cho cả 2 nút -> bắt tức thì kể cả cú bấm cực nhanh
  attachInterrupt(digitalPinToInterrupt(PIN_BTN_SOS),    isrBtnSos,    FALLING);
  attachInterrupt(digitalPinToInterrupt(PIN_BTN_CANCEL), isrBtnCancel, FALLING);

  // 2. I2C cho SHT40 & INA219
  Wire.begin(I2C_SDA, I2C_SCL);
  shtOK = sht4.begin();
  Serial.printf("[SHT40 ] %s\n", shtOK ? "OK" : "KHONG TIM THAY (bo qua)");
  if (shtOK) {
    sht4.setPrecision(SHT4X_LOW_PRECISION); // Đọc nhanh ~1.6ms để không làm trễ loop()
    sht4.setHeater(SHT4X_NO_HEATER);
  }

  inaOK = ina219.begin();
  Serial.printf("[INA219] %s\n", inaOK ? "OK" : "KHONG TIM THAY (bo qua)");

  // 3. GPS UART1 (chỉ dùng RX = GPIO 13 để không xung đột còi GPIO 14)
  GPS_Serial.begin(GPS_BAUD, SERIAL_8N1, GPS_RX, GPS_TX);
  Serial.printf("[GPS   ] UART1 khoi tao (RX=GPIO%d, TX=unused)\n", GPS_RX);

  // 4. BMI160 (SPI)
  pinMode(BMI160_CS, OUTPUT);
  digitalWrite(BMI160_CS, HIGH);
  spi.begin(PIN_SCK, PIN_MISO, PIN_MOSI, -1);
  imuOK = bmi160Init();
  if (!imuOK) {
    Serial.println("[LOI] Khong tim thay BMI160! Kiem tra lai day SPI.");
    while (1) {
      buzzerDriveOn(2000); delay(100);
      buzzerDriveOff();    delay(900);
    }
  }

  // 5. Mô hình AI TFLite Micro (FallNet_Tiny_50Hz)
  if (!initTFLite()) {
    Serial.println("[LOI] Khong khoi tao duoc TensorFlow Lite Model!");
    while (1) delay(1000);
  }

  // 6. ESP-NOW (Channel 1 -> ESP8266 Receiver)
  espNowOK = initEspNow();

  // 7. Đọc cảm biến & báo nấc pin 1 lần qua còi lúc bật nguồn
  updateSensorsAndBattery(true);

  // Chờ 4 giây ổn định ban đầu trước khi cho phép AI báo té ngã (tránh rung khi cắm nguồn)
  fallCooldownUntil = millis() + BOOT_GRACE_MS;

  Serial.println("[OK] He thong da san sang!\n");
}

// ==================== LOOP (HOÀN TOÀN NON-BLOCKING) ====================
void loop() {
  unsigned long now = millis();

  // 1. Đọc dữ liệu GPS liên tục từ UART1
  while (GPS_Serial.available() > 0) {
    gps.encode(GPS_Serial.read());
  }

  // 2. Xử lý 2 nút nhấn (SOS giữ lâu / Hủy báo động giả)
  handleButtons();

  // 3. Cập nhật còi theo mức ưu tiên (SOS > FALL > Báo pin)
  updateBuzzer();

  // 4. Đọc SHT40 + INA219 & theo dõi mốc pin mỗi 2 giây
  static unsigned long lastSensorMs = 0;
  if (now - lastSensorMs >= SENSOR_INTERVAL_MS) {
    lastSensorMs = now;
    updateSensorsAndBattery(false);
  }

  // 5. Gửi ESP-NOW định kỳ:
  //    - Đang báo động (FALL hoặc SOS): gửi lặp mỗi 3s kèm GPS/nhiệt độ mới nhất
  //    - Bình thường: gửi heartbeat mỗi 10s
  static unsigned long lastHeartbeatMs = 0;
  if (alarmMode == ALARM_SOS && (now - lastAlarmSendMs >= ALARM_RESEND_MS)) {
    lastAlarmSendMs = now;
    sendEspNowPacket(STATUS_SOS_EMERGENCY, 1.0f);
  } else if (alarmMode == ALARM_FALL && (now - lastAlarmSendMs >= ALARM_RESEND_MS)) {
    lastAlarmSendMs = now;
    sendEspNowPacket(STATUS_FALL_DETECTED, lastFallProb);
  } else if (alarmMode == ALARM_NONE && (now - lastHeartbeatMs >= HEARTBEAT_MS)) {
    lastHeartbeatMs = now;
    sendEspNowPacket(STATUS_NORMAL, 0.0f);
  }

  // 6. Đọc FIFO BMI160 mỗi 20 ms (50 Hz)
  static unsigned long lastImuPoll = 0;
  if (now - lastImuPoll >= 20) {
    lastImuPoll = now;

    uint16_t len = bmiFifoLen();
    if (len >= 1000) {
      bmiWrite(0x7E, 0xB0); // Chống tràn FIFO
      return;
    }

    uint16_t frames = len / 12;
    uint8_t buf[12];
    while (frames--) {
      bmiBurst(0x24, buf, 12);

      int16_t raw_gx = (int16_t)(buf[1] << 8 | buf[0]);
      int16_t raw_gy = (int16_t)(buf[3] << 8 | buf[2]);
      int16_t raw_gz = (int16_t)(buf[5] << 8 | buf[4]);
      int16_t raw_ax = (int16_t)(buf[7] << 8 | buf[6]);
      int16_t raw_ay = (int16_t)(buf[9] << 8 | buf[8]);
      int16_t raw_az = (int16_t)(buf[11] << 8 | buf[10]);

      float ax = (raw_ax / ACC_LSB) * G_TO_MS2;
      float ay = (raw_ay / ACC_LSB) * G_TO_MS2;
      float az = (raw_az / ACC_LSB) * G_TO_MS2;

      float gx = (raw_gx / GYR_LSB) * DEG_TO_RAD_F;
      float gy = (raw_gy / GYR_LSB) * DEG_TO_RAD_F;
      float gz = (raw_gz / GYR_LSB) * DEG_TO_RAD_F;

#if MODEL_50HZ_MOUNT_FLIP_X == 1
      ay = -ay; az = -az;
      gy = -gy; gz = -gz;
#endif

      pushSample(ax, ay, az, gx, gy, gz);
    }
  }

  delay(2);
}
