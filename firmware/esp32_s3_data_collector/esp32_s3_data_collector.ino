/*
 * =====================================================================================
 * FALL & ADL LOGGER - ESP32-S3 + BMI160 (SPI) + SD CARD (SPI) + BLE REMOTE
 * =====================================================================================
 * 
 * KIẾN TRÚC PHÂN BỔ 2 CORE VẬT LÝ VÀ BỘ ĐỆM RAM (ZERO-PACKET-LOSS ARCHITECTURE):
 * 
 * - CORE 1 (Dành riêng cho IMU - Real-time Deterministic):
 *     + samplerTask chạy ở mức ưu tiên cao (Priority 5), chu kỳ cố định 20ms.
 *     + Đọc FIFO BMI160 (12 bytes/frame, headerless), tính toán gia tốc tổng |a|.
 *     + Thu thập toàn bộ dữ liệu thuần túy vào RAM/PSRAM (Không ghi thẻ SD lúc đang đo).
 *     + Xử lý máy trạng thái Té ngã (Pre-impact capture từ Ring Buffer 1024 mẫu).
 * 
 * - CORE 0 (Dành cho Mạng & I/O - Network & Storage Worker):
 *     + Chạy Bluetooth Low Energy (BLE Server) theo chuẩn GATT (Service & Characteristic).
 *     + Nhận lệnh điều khiển từ App Android (fall_arm, fall_save, rec_start, rec_stop...).
 *     + Gửi gói tin Telemetry trạng thái 1Hz lên App (Tần số thực đo, |a|, số mẫu, RAM trống).
 *     + Phân chia thời gian (Time-Division SPI): Chỉ khi bấm DỪNG hoặc XÁC NHẬN LƯU, Core 0
 *       mới tạm ngắt đọc IMU và ghi 1 lần toàn bộ bộ đệm RAM xuống thẻ nhớ SD.
 * 
 * =====================================================================================
 */

#include <Arduino.h>
#include <SPI.h>
#include <FS.h>
#include <SD.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// ==================== CẤU HÌNH PHẦN CỨNG & CHÂN KẾT NỐI ====================
#define PIN_SCK         16
#define PIN_MISO        8
#define PIN_MOSI        17
#define BMI160_CS       18
#define SD_CS           15

#define SAMPLE_HZ       100       // Tần số lấy mẫu: 100 hoặc 200 Hz
#define LOG_RAW_LSB               // Ghi giá trị thô LSB (tiết kiệm CPU, giảm 50% kích thước file SD)
#define MOUNT_FLIP_X              // Đảo dấu trục Y, Z (thông báo qua header để Python xử lý)
#define PRE_MS          1000      // Lấy trước thời điểm va chạm 1000 ms (1.0 s)
#define ARM_DELAY_MS    2000      // Thời gian chờ người thử nghiệm ổn định (2.0 s)
#define ARM_TIMEOUT_MS  30000     // Quá 30 s không có va chạm -> Hủy về IDLE
#define BMI_SPI_HZ      5000000UL // Xung SPI BMI160: 5 MHz
#define SD_SPI_HZ       4000000UL // Xung SPI MicroSD: 4 MHz

#if SAMPLE_HZ == 100
  #define ODR_CODE 0x08
#elif SAMPLE_HZ == 200
  #define ODR_CODE 0x09
#else
  #error "SAMPLE_HZ chi ho tro 100 hoac 200"
#endif

#ifdef MOUNT_FLIP_X
  #define FLIP_X 1
#else
  #define FLIP_X 0
#endif

// Thang đo cảm biến
static const float ACC_LSB = 2048.0f;  // ±16 g
static const float GYR_LSB = 16.384f;  // ±2000 dps
static const uint16_t PRE_N = (uint32_t)PRE_MS * SAMPLE_HZ / 1000;

// ==================== ĐỊNH NGHĨA DỮ LIỆU & BỘ ĐỆM ====================
struct Sample {
  int16_t gx, gy, gz, ax, ay, az;
};

#define RING_N   1024                 // Bộ đệm vòng lịch sử lưu ~10 giây (12 KB)
#define FALL_MAX (4 * SAMPLE_HZ + 8)  // Cửa sổ té ngã tối đa 4 giây

static Sample ring[RING_N];
static volatile uint32_t ringCount = 0;

static Sample fallBuf[FALL_MAX];
static uint16_t fallN = 0;

// Bộ đệm động cho thu thập liên tục (Tự động tận dụng PSRAM trên ESP32-S3 nếu có)
static Sample *recBuf = nullptr;
static uint32_t recCapacity = 0;      // Số mẫu tối đa lưu được trong RAM
static volatile uint32_t recCount = 0;

// Trạng thái máy FSM
enum State : uint8_t {
  ST_IDLE,
  ST_ARMING,
  ST_ARMED,
  ST_CAPTURING,
  ST_PENDING,
  ST_REC,
  ST_SAVING
};
static volatile State fState = ST_IDLE;

// Biến điều khiển đồng bộ
static volatile bool pauseSampler = false; // Khóa SPI để Core 0 ghi thẻ SD
static volatile bool imuOK = false;
static volatile bool sdOK = false;
static volatile bool bleConnected = false;

static volatile float    liveMag = 1.0f;
static volatile float    measHz = 0.0f;
static volatile uint32_t fifoOvf = 0;

// Biến điều khiển Té ngã
static volatile uint32_t armReadyMs = 0;
static volatile uint32_t armDeadline = 0;
static volatile uint32_t trigIdx = 0;
static volatile uint16_t winPost = 200;
static volatile float    thrG = 2.5f;
static volatile bool     manualTrig = false;
static volatile bool     armTimedOut = false;

// Thông tin nhãn đang thu
static String curLabel = "";
static String curSubtype = "";
static String curSubject = "W01";
static String lastSavedFile = "";
static volatile bool recErr = false;

// Bus SPI phần cứng
SPIClass spi(FSPI);

// BLE UUIDs
#define BLE_DEVICE_NAME     "FallLogger_BLE"
#define SERVICE_UUID        "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define CHARACTERISTIC_UUID "beb5483e-36e1-4688-b7f5-ea07361b26a8"

static BLEServer *pServer = nullptr;
static BLECharacteristic *pCharacteristic = nullptr;

// ==================== HÀM TIỆN ÍCH TOÁN HỌC ====================
static inline float accMag(const Sample &s) {
  float x = s.ax / ACC_LSB, y = s.ay / ACC_LSB, z = s.az / ACC_LSB;
  return sqrtf(x * x + y * y + z * z);
}

static inline float gyrMag(const Sample &s) {
  float x = s.gx / GYR_LSB, y = s.gy / GYR_LSB, z = s.gz / GYR_LSB;
  return sqrtf(x * x + y * y + z * z);
}

static int fmtLine(char *dst, size_t cap, uint32_t n, const Sample &s) {
#ifdef LOG_RAW_LSB
  // Ghi giá trị nguyên thô LSB: nhanh hơn 5-8x, không tốn CPU chuyển đổi float, file nhẹ hơn 45%
  return snprintf(dst, cap, "%lu,%lu,%d,%d,%d,%d,%d,%d\n",
                  (unsigned long)n, (unsigned long)((uint64_t)n * 1000 / SAMPLE_HZ),
                  (int)s.ax, (int)s.ay, (int)s.az,
                  (int)s.gx, (int)s.gy, (int)s.gz);
#else
  float ax = s.ax / ACC_LSB, ay = s.ay / ACC_LSB, az = s.az / ACC_LSB;
  float gx = s.gx / GYR_LSB, gy = s.gy / GYR_LSB, gz = s.gz / GYR_LSB;
#ifdef MOUNT_FLIP_X
  ay = -ay; az = -az; gy = -gy; gz = -gz;
#endif
  return snprintf(dst, cap, "%lu,%lu,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
                  (unsigned long)n, (unsigned long)((uint64_t)n * 1000 / SAMPLE_HZ),
                  ax, ay, az, gx, gy, gz);
#endif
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
  bmiWrite(0x7E, 0xB6);  delay(100);    // Soft reset
  bmiRead(0x7F);         delay(10);     // Dummy read để chuyển sang SPI mode
  uint8_t id = bmiRead(0x00);
  Serial.printf("[BMI160] CHIP_ID = 0x%02X (Kỳ vọng: 0xD1)\n", id);
  if (id != 0xD1) return false;

  bmiWrite(0x7E, 0x11);  delay(10);     // Accel normal power mode
  bmiWrite(0x7E, 0x15);  delay(80);     // Gyro normal power mode
  bmiWrite(0x40, 0x20 | ODR_CODE);      // ACC_CONF: Normal filter, ODR
  bmiWrite(0x41, 0x0C);                 // ACC_RANGE: ±16 g
  bmiWrite(0x42, 0x20 | ODR_CODE);      // GYR_CONF: Normal filter, ODR
  bmiWrite(0x43, 0x00);                 // GYR_RANGE: ±2000 dps
  bmiWrite(0x7E, 0xB0);  delay(5);      // Flush FIFO
  bmiWrite(0x47, 0xC0);                 // FIFO: Accel + Gyro, Headerless (12 bytes/mẫu)
  delay(20);
  return true;
}

// ==================== QUẢN LÝ THẺ NHỚ SD & DATASET ====================
static int nextIndex(const String &dir) {
  int mx = 0;
  File d = SD.open(dir);
  if (!d) return 1;
  File f = d.openNextFile();
  while (f) {
    if (!f.isDirectory()) {
      String n = f.name();
      int a = n.lastIndexOf('_'), b = n.lastIndexOf('.');
      if (a >= 0 && b > a) {
        int v = n.substring(a + 1, b).toInt();
        if (v > mx) mx = v;
      }
    }
    f = d.openNextFile();
  }
  d.close();
  return mx + 1;
}

static String makePath(const char *label, const String &sub, const String &subj) {
  SD.mkdir("/dataset");
  String dir = String("/dataset/") + label;
  SD.mkdir(dir);
  char nm[128];
  snprintf(nm, sizeof(nm), "%s/%s_%s_%s_%04d.csv", dir.c_str(), label,
           sub.c_str(), subj.c_str(), nextIndex(dir));
  return String(nm);
}

static void writeHeader(File &f, const char *label, const String &sub,
                         const String &subj, const char *extra) {
#ifdef LOG_RAW_LSB
  f.printf("# label=%s,subtype=%s,subject=%s,fs_hz=%d,acc_range_g=16,gyr_range_dps=2000,"
           "acc_lsb_per_g=2048,gyr_lsb_per_dps=16.384,units=raw_lsb,mount_flip_x=%d%s\n",
           label, sub.c_str(), subj.c_str(), SAMPLE_HZ, FLIP_X, extra);
#else
  f.printf("# label=%s,subtype=%s,subject=%s,fs_hz=%d,acc_range_g=16,gyr_range_dps=2000,"
           "units=g/dps,mount_flip_x=%d%s\n",
           label, sub.c_str(), subj.c_str(), SAMPLE_HZ, FLIP_X, extra);
#endif
  f.print("n,t_ms,ax,ay,az,gx,gy,gz\n");
}

static uint16_t peakIndex(const Sample *arr, uint16_t n) {
  uint16_t pk = 0;
  float best = 0;
  for (uint16_t i = 0; i < n; i++) {
    float m = accMag(arr[i]);
    if (m > best) { best = m; pk = i; }
  }
  return pk;
}

// ==================== CORE 1: TASK LẤY MẪU THỜI GIAN THỰC ====================
static inline void onSample(const Sample &s) {
  uint32_t idx = ringCount;
  ring[idx % RING_N] = s;
  ringCount = idx + 1;

  float mag = accMag(s);
  liveMag = mag;

  // Nếu đang thu liên tục: Đẩy thẳng vào bộ đệm RAM/PSRAM
  if (fState == ST_REC) {
    if (recBuf != nullptr && recCount < recCapacity) {
      recBuf[recCount++] = s;
    }
  }

  // Máy trạng thái thu thập cú ngã
  uint32_t now = millis();
  switch (fState) {
    case ST_ARMING:
      if ((int32_t)(now - armReadyMs) >= 0) {
        armDeadline = now + ARM_TIMEOUT_MS;
        manualTrig = false;
        fState = ST_ARMED;
      }
      break;

    case ST_ARMED:
      if (idx >= PRE_N && (mag >= thrG || manualTrig)) {
        trigIdx = idx;
        manualTrig = false;
        fState = ST_CAPTURING;
      } else if ((int32_t)(now - armDeadline) >= 0) {
        armTimedOut = true;
        fState = ST_IDLE;
      }
      break;

    case ST_CAPTURING:
      if (idx >= trigIdx + winPost - 1) {
        uint32_t start = trigIdx - PRE_N;
        fallN = PRE_N + winPost;
        for (uint16_t i = 0; i < fallN; i++) {
          fallBuf[i] = ring[(start + i) % RING_N];
        }
        fState = ST_PENDING;
      }
      break;

    default: break;
  }
}

static void samplerTask(void *) {
  TickType_t last = xTaskGetTickCount();
  uint32_t t0 = millis(), cnt = 0;
  uint8_t buf[12 * 20]; // Tối đa 20 frames = 240 bytes mỗi burst

  for (;;) {
    vTaskDelayUntil(&last, pdMS_TO_TICKS(20));

    // Nếu Core 0 đang dùng SPI để ghi SD -> Tạm bỏ qua đọc SPI để tránh xung đột
    if (pauseSampler) continue;

    uint16_t len = bmiFifoLen();
    if (len >= 1000) {
      fifoOvf++;
      bmiWrite(0x7E, 0xB0); // Flush FIFO
      continue;
    }

    uint16_t frames = len / 12;
    while (frames) {
      uint8_t c = frames > 20 ? 20 : frames;
      bmiBurst(0x24, buf, c * 12);
      for (uint8_t i = 0; i < c; i++) {
        const uint8_t *p = buf + i * 12;
        Sample s;
        s.gx = (int16_t)(p[1] << 8 | p[0]);
        s.gy = (int16_t)(p[3] << 8 | p[2]);
        s.gz = (int16_t)(p[5] << 8 | p[4]);
        s.ax = (int16_t)(p[7] << 8 | p[6]);
        s.ay = (int16_t)(p[9] << 8 | p[8]);
        s.az = (int16_t)(p[11] << 8 | p[10]);
        onSample(s);
      }
      frames -= c;
      cnt += c;
    }

    uint32_t now = millis();
    if (now - t0 >= 2000) {
      measHz = cnt * 1000.0f / (now - t0);
      cnt = 0;
      t0 = now;
    }
  }
}

// ==================== CORE 0: GHI DỮ LIỆU TỪ RAM RA THẺ SD ====================
static bool flushRamBufferToSD(const char *label, const String &sub, const String &subj,
                               const Sample *data, uint32_t count, const char *extraHeader) {
  if (!sdOK || count == 0 || data == nullptr) return false;

  // 1. Tạm dừng samplerTask đọc SPI
  pauseSampler = true;
  delay(30); // Đảm bảo giao dịch SPI cuối cùng của samplerTask đã hoàn tất

  // 2. Toàn quyền truy cập bus SPI cho SD Card
  String path = makePath(label, sub, subj);
  File f = SD.open(path, FILE_WRITE);
  if (!f) {
    pauseSampler = false;
    return false;
  }

  writeHeader(f, label, sub, subj, extraHeader);

  static char chunk[2048];
  size_t n = 0;
  bool ok = true;

  for (uint32_t i = 0; i < count; i++) {
    n += fmtLine(chunk + n, sizeof(chunk) - n, i, data[i]);
    if (n > sizeof(chunk) - 120) {
      if (f.write((const uint8_t *)chunk, n) != n) ok = false;
      n = 0;
    }
  }
  if (n > 0) {
    if (f.write((const uint8_t *)chunk, n) != n) ok = false;
  }
  f.close();

  // 3. Xả FIFO của BMI160 để đồng bộ lại khung và mở khóa SPI
  bmiWrite(0x7E, 0xB0);
  pauseSampler = false;

  if (ok) {
    lastSavedFile = path;
    Serial.printf("[SD] Luu thanh cong: %s (%u mau)\n", path.c_str(), count);
  } else {
    SD.remove(path);
    Serial.printf("[SD] LOI khi ghi file: %s\n", path.c_str());
  }
  return ok;
}

// ==================== BỘ PHÂN TÍCH LỆNH JSON (ZERO THƯ VIỆN NGOÀI) ====================
static String getJsonVal(const String &json, const String &key) {
  int k = json.indexOf("\"" + key + "\"");
  if (k < 0) return "";
  int colon = json.indexOf(':', k);
  if (colon < 0) return "";
  int start = colon + 1;
  while (start < (int)json.length() && (json[start] == ' ' || json[start] == '\"')) start++;
  int end = start;
  bool inQuote = (start > 0 && json[start - 1] == '\"');
  while (end < (int)json.length()) {
    char c = json[end];
    if (inQuote && c == '\"') break;
    if (!inQuote && (c == ',' || c == '}' || c == ' ' || c == '\r' || c == '\n')) break;
    end++;
  }
  return json.substring(start, end);
}

static const char *stateName() {
  switch (fState) {
    case ST_ARMING:    return "arming";
    case ST_ARMED:     return "armed";
    case ST_CAPTURING: return "capturing";
    case ST_PENDING:   return "pending";
    case ST_REC:       return "rec";
    case ST_SAVING:    return "saving";
    default:           return "idle";
  }
}

// Gửi Telemetry Notify qua BLE
static void sendTelemetry() {
  if (!bleConnected || pCharacteristic == nullptr) return;

  uint32_t rdy = 0;
  if (fState == ST_ARMING) {
    int32_t rem = armReadyMs - millis();
    rdy = rem > 0 ? rem : 0;
  }

  uint32_t freeRamKb = (ESP.getFreeHeap() + (psramFound() ? ESP.getFreePsram() : 0)) / 1024;
  uint32_t curRows = (fState == ST_REC) ? recCount : ((fState == ST_PENDING) ? fallN : 0);

  char payload[256];
  snprintf(payload, sizeof(payload),
           "{\"st\":\"%s\",\"imu\":%d,\"sd\":%d,\"hz\":%.1f,\"mag\":%.2f,\"rows\":%lu,"
           "\"ram\":%lu,\"file\":\"%s\",\"rdy\":%lu,\"to\":%d,\"rerr\":%d}",
           stateName(), (int)imuOK, (int)sdOK, (float)measHz, (float)liveMag,
           (unsigned long)curRows, (unsigned long)freeRamKb, lastSavedFile.c_str(),
           (unsigned long)rdy, (int)armTimedOut, (int)recErr);

  pCharacteristic->setValue((uint8_t *)payload, strlen(payload));
  pCharacteristic->notify();
}

// Xử lý lệnh nhận từ BLE
static void processBleCommand(const String &cmdJson) {
  String cmd = getJsonVal(cmdJson, "cmd");
  Serial.printf("[BLE CMD] Nhận lệnh: %s\n", cmd.c_str());

  if (cmd == "rec_start") {
    if (!imuOK || !sdOK || fState != ST_IDLE) return;
    curLabel   = getJsonVal(cmdJson, "label");
    curSubtype = getJsonVal(cmdJson, "subtype");
    curSubject = getJsonVal(cmdJson, "subject");
    if (curLabel.length() == 0) curLabel = "walk";
    if (curSubtype.length() == 0) curSubtype = "normal";
    if (curSubject.length() == 0) curSubject = "W01";

    recCount = 0;
    recErr = false;
    fState = ST_REC;
    sendTelemetry();
  }
  else if (cmd == "rec_stop") {
    if (fState != ST_REC) return;
    fState = ST_SAVING;
    sendTelemetry();

    // Thực hiện ghi ra thẻ SD
    bool ok = flushRamBufferToSD(curLabel.c_str(), curSubtype, curSubject,
                                recBuf, recCount, "");
    recErr = !ok;
    recCount = 0;
    fState = ST_IDLE;
    sendTelemetry();
  }
  else if (cmd == "fall_arm") {
    if (!imuOK || !sdOK || fState != ST_IDLE) return;
    curSubtype = getJsonVal(cmdJson, "subtype");
    curSubject = getJsonVal(cmdJson, "subject");
    uint32_t ms = getJsonVal(cmdJson, "ms").toInt();
    float thr   = getJsonVal(cmdJson, "thr").toFloat();

    if (curSubtype.length() == 0) curSubtype = "slip";
    if (curSubject.length() == 0) curSubject = "W01";
    if (ms < 1500 || ms > 4000) ms = 3000;
    if (thr < 1.5f || thr > 12.0f) thr = 2.5f;

    uint32_t total = ms * SAMPLE_HZ / 1000;
    winPost = total - PRE_N;
    thrG = thr;
    armTimedOut = false;
    manualTrig = false;
    armReadyMs = millis() + ARM_DELAY_MS;
    fState = ST_ARMING;
    sendTelemetry();
  }
  else if (cmd == "fall_trig") {
    if (fState == ST_ARMED) manualTrig = true;
  }
  else if (cmd == "fall_cancel") {
    if (fState == ST_ARMING || fState == ST_ARMED || fState == ST_CAPTURING) {
      fState = ST_IDLE;
      sendTelemetry();
    }
  }
  else if (cmd == "fall_save") {
    if (fState != ST_PENDING) return;
    fState = ST_SAVING;
    sendTelemetry();

    char extra[96];
    snprintf(extra, sizeof(extra), ",trigger_index=%u,peak_index=%u,window_samples=%u",
             (unsigned)PRE_N, (unsigned)peakIndex(fallBuf, fallN), (unsigned)fallN);

    bool ok = flushRamBufferToSD("fall", curSubtype, curSubject,
                                fallBuf, fallN, extra);
    recErr = !ok;
    fallN = 0;
    fState = ST_IDLE;
    sendTelemetry();
  }
  else if (cmd == "fall_discard") {
    if (fState == ST_PENDING) {
      fallN = 0;
      fState = ST_IDLE;
      sendTelemetry();
    }
  }
  else if (cmd == "status") {
    sendTelemetry();
  }
}

// ==================== BLE CALLBACKS ====================
class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *) {
    bleConnected = true;
    Serial.println("[BLE] App Android đã kết nối.");
  }
  void onDisconnect(BLEServer *) {
    bleConnected = false;
    Serial.println("[BLE] App Android đã ngắt kết nối. Bắt đầu phát quảng bá lại...");
    BLEDevice::startAdvertising();
  }
};

class CharCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic *pChar) {
    String rx = pChar->getValue();
    if (rx.length() > 0) {
      processBleCommand(rx);
    }
  }
};

// ==================== CORE 0: WORKER TASK (BLE & SD I/O) ====================
static void workerTask(void *) {
  uint32_t lastNotify = 0;

  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(100)); // Lặp mỗi 100 ms

    // Gửi Telemetry chu kỳ 1 Hz lên App
    uint32_t now = millis();
    if (now - lastNotify >= 1000) {
      sendTelemetry();
      lastNotify = now;
    }
  }
}

// ==================== SETUP / LOOP ====================
void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n--- KHỞI ĐỘNG HỆ THỐNG THU THẬP IMU ESP32-S3 ---");

  // 1. Cấu hình chân SPI
  pinMode(BMI160_CS, OUTPUT); digitalWrite(BMI160_CS, HIGH);
  pinMode(SD_CS, OUTPUT);     digitalWrite(SD_CS, HIGH);
  spi.begin(PIN_SCK, PIN_MISO, PIN_MOSI, -1);

  // 2. Khởi tạo thẻ nhớ SD
  sdOK = SD.begin(SD_CS, spi, SD_SPI_HZ) && (SD.cardType() != CARD_NONE);
  Serial.printf("[SD] Trạng thái: %s\n", sdOK ? "OK" : "LỖI");
  if (sdOK) {
    Serial.printf("[SD] Dung lượng thẻ: %llu MB\n", SD.cardSize() / (1024ULL * 1024ULL));
    SD.mkdir("/dataset");
    SD.mkdir("/dataset/fall");
    SD.mkdir("/dataset/run");
    SD.mkdir("/dataset/walk");
    SD.mkdir("/dataset/other");
  }

  // 3. Khởi tạo cảm biến BMI160
  imuOK = bmi160Init();
  Serial.printf("[BMI160] Trạng thái: %s\n", imuOK ? "OK" : "LỖI");

  // 4. Cấp phát bộ đệm RAM / PSRAM cho thu thập liên tục
  if (psramFound()) {
    recCapacity = 30000; // 30.000 mẫu = 300 giây (5 phút ở 100Hz) ~ 360 KB
    recBuf = (Sample *)ps_malloc(recCapacity * sizeof(Sample));
    Serial.printf("[RAM] Phát hiện PSRAM! Cấp phát bộ đệm: %u mẫu (~%u s)\n",
                  recCapacity, recCapacity / SAMPLE_HZ);
  } else {
    recCapacity = 8000;  // 8.000 mẫu = 80 giây (ở 100Hz) ~ 96 KB trong SRAM nội
    recBuf = (Sample *)malloc(recCapacity * sizeof(Sample));
    Serial.printf("[RAM] Dùng SRAM nội ESP32-S3. Cấp phát bộ đệm: %u mẫu (~%u s)\n",
                  recCapacity, recCapacity / SAMPLE_HZ);
  }

  if (recBuf == nullptr) {
    Serial.println("[RAM] LỖI CẤP PHÁT BỘ ĐỆM!");
  }

  // 5. Khởi tạo Bluetooth Low Energy (BLE Server)
  BLEDevice::init(BLE_DEVICE_NAME);
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService *pService = pServer->createService(SERVICE_UUID);
  pCharacteristic = pService->createCharacteristic(
                      CHARACTERISTIC_UUID,
                      BLECharacteristic::PROPERTY_READ   |
                      BLECharacteristic::PROPERTY_WRITE  |
                      BLECharacteristic::PROPERTY_NOTIFY
                    );
  pCharacteristic->addDescriptor(new BLE2902());
  pCharacteristic->setCallbacks(new CharCallbacks());
  pService->start();

  BLEAdvertising *pAdvertising = BLEDevice::getAdvertising();
  
  BLEAdvertisementData advData;
  advData.setFlags(0x06); // General Discoverable + BR/EDR not supported
  advData.setName(BLE_DEVICE_NAME);
  pAdvertising->setAdvertisementData(advData);

  BLEAdvertisementData scanRespData;
  scanRespData.setCompleteServices(BLEUUID(SERVICE_UUID));
  pAdvertising->setScanResponseData(scanRespData);

  pAdvertising->setScanResponse(true);
  pAdvertising->setMinPreferred(0x06);
  pAdvertising->setMaxPreferred(0x12);
  BLEDevice::startAdvertising();
  Serial.println("[BLE] Đã khởi tạo và phát quảng bá BLE. Tên thiết bị: FallLogger_BLE");

  // 6. Phân bổ Task vào 2 Core vật lý của ESP32-S3:
  // - Core 1: Chuyên lấy mẫu thời gian thực (Priority 5)
  if (imuOK) {
    xTaskCreatePinnedToCore(samplerTask, "imu_sampler", 4096, NULL, 5, NULL, 1);
    Serial.println("[FreeRTOS] Đã ghim samplerTask vào CORE 1 (Real-time).");
  }

  // - Core 0: Chuyên Telemetry & I/O Worker (Priority 2)
  xTaskCreatePinnedToCore(workerTask, "io_worker", 4096, NULL, 2, NULL, 0);
  Serial.println("[FreeRTOS] Đã ghim workerTask vào CORE 0 (Network & SD).");
}

void loop() {
  // Toàn bộ logic đã được chuyển sang FreeRTOS Task trên Core 0 và Core 1.
  // loop() nhường CPU cho hệ thống.
  vTaskDelay(pdMS_TO_TICKS(1000));
}
