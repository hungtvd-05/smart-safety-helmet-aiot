/*
 * =====================================================================================
 * ESP8266 ESP-NOW RECEIVER — HỖ TRỢ NHIỀU MŨ (RING QUEUE 8 GÓI) + XUẤT JSON CHO WEB MAP
 * =====================================================================================
 * - Kênh WiFi cố định: Channel 1 (khớp với tất cả ESP32-S3 Transmitter)
 * - Dùng hàng đợi Ring Buffer (RX_QUEUE_SIZE = 8) tránh ghi đè gói khi nhiều mũ gửi cùng lúc
 * - Xuất đồng thời:
 *     1) Log tiếng Việt dễ đọc cho Serial Monitor
 *     2) Dòng "JSON:{...}" chuẩn hóa cho Web Dashboard Streamlit đọc qua USB Serial
 * =====================================================================================
 */

#include <ESP8266WiFi.h>
#include <espnow.h>

enum AlertStatus : uint8_t {
  STATUS_NORMAL        = 0,  // Bình thường / Heartbeat / Đã tắt SOS
  STATUS_FALL_DETECTED = 1,  // AI phát hiện té ngã
  STATUS_SOS_EMERGENCY = 2,  // Người dùng nhấn giữ nút SOS khẩn cấp
  STATUS_FALSE_ALARM   = 3   // Người dùng nhấn nút 2 hủy báo động giả
};

// Phải giống hệt từng trường và thứ tự với bên ESP32-S3 (41 bytes)
typedef struct __attribute__((packed)) struct_message {
  uint8_t  node_id;        // ID thiết bị (Mũ 1 = 1, Mũ 2 = 2, ...)
  uint8_t  status;         // AlertStatus (0..3)
  uint8_t  battery_pct;    // Phần trăm pin (0..100%)
  uint8_t  gps_valid;      // 1 = có GPS fix, 0 = chưa có
  uint8_t  satellites;     // Số vệ tinh GPS
  float    fall_prob;      // Xác suất té ngã từ model AI (0.0..1.0)
  float    temperature;    // Nhiệt độ SHT40 (°C)
  float    humidity;       // Độ ẩm SHT40 (%)
  float    battery_v;      // Điện áp pin INA219 (V)
  double   latitude;       // Vĩ độ
  double   longitude;      // Kinh độ
  uint32_t counter;        // Số thứ tự gói tin
} struct_message;

// Hàng đợi vòng chứa tối đa 8 gói tin đến cùng lúc từ nhiều mũ
#define RX_QUEUE_SIZE 8

struct RxItem {
  struct_message data;
  uint8_t mac[6];
};

static RxItem rxQueue[RX_QUEUE_SIZE];
static volatile uint8_t qHead = 0;
static volatile uint8_t qTail = 0;
static volatile uint8_t badPacketLen = 0;
static volatile uint32_t droppedPackets = 0;

static const char *statusToText(uint8_t st) {
  switch (st) {
    case STATUS_FALL_DETECTED: return "!!! CANH BAO TE NGA (FALL) !!!";
    case STATUS_SOS_EMERGENCY: return "!!! KHAN CAP (SOS) !!!";
    case STATUS_FALSE_ALARM:   return "DA HUY BAO DONG GIA (AN TOAN)";
    default:                   return "BINH THUONG";
  }
}

void OnDataRecv(uint8_t *mac, uint8_t *data, uint8_t len) {
  if (len != sizeof(struct_message)) {
    badPacketLen = len;
    return;
  }

  uint8_t nextHead = (qHead + 1) % RX_QUEUE_SIZE;
  if (nextHead == qTail) {
    droppedPackets++;
    return; // Hàng đợi đầy
  }

  memcpy((void *)&rxQueue[qHead].data, data, sizeof(struct_message));
  memcpy((void *)rxQueue[qHead].mac, mac, 6);
  qHead = nextHead;
}

static void printPacket(const struct_message &d, const uint8_t *mac) {
  char macStr[18];
  snprintf(macStr, sizeof(macStr), "%02X:%02X:%02X:%02X:%02X:%02X",
           mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);

  // 1) Dòng JSON chuẩn hóa cho Streamlit Dashboard đọc tự động qua USB Serial
  Serial.printf("JSON:{\"node_id\":%u,\"mac\":\"%s\",\"status\":%u,\"battery_pct\":%u,"
                "\"battery_v\":%.2f,\"gps_valid\":%u,\"satellites\":%u,"
                "\"lat\":%.6f,\"lon\":%.6f,\"fall_prob\":%.4f,"
                "\"temp\":%.2f,\"hum\":%.1f,\"counter\":%lu}\n",
                d.node_id, macStr, d.status, d.battery_pct,
                d.battery_v, d.gps_valid, d.satellites,
                d.latitude, d.longitude, d.fall_prob,
                d.temperature, d.humidity, (unsigned long)d.counter);

  // 2) Log chi tiết dễ đọc trên Serial Monitor
  bool isAlert = (d.status == STATUS_FALL_DETECTED || d.status == STATUS_SOS_EMERGENCY);
  Serial.println(isAlert ? "================================================================"
                         : "----------------------------------------------------------------");
  Serial.printf("Node %u | MAC %s | Goi #%lu | %s\n",
                d.node_id, macStr, (unsigned long)d.counter, statusToText(d.status));
  if (d.status == STATUS_FALL_DETECTED) {
    Serial.printf("  AI P(Fall) : %.1f %%\n", d.fall_prob * 100.0f);
  }
  if (d.temperature > -100.0f) {
    Serial.printf("  Moi truong : %.2f C | %.1f %% | Pin: %u%% (%.2fV)\n",
                  d.temperature, d.humidity, d.battery_pct, d.battery_v);
  } else {
    Serial.printf("  Pin        : %u%% (%.2fV)\n", d.battery_pct, d.battery_v);
  }
  if (d.gps_valid) {
    Serial.printf("  GPS        : %.6f, %.6f (Sat: %u) -> https://maps.google.com/?q=%.6f,%.6f\n",
                  d.latitude, d.longitude, d.satellites, d.latitude, d.longitude);
  } else {
    Serial.printf("  GPS        : Chua co fix (Sat: %u)\n", d.satellites);
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  WiFi.setSleepMode(WIFI_NONE_SLEEP);
  wifi_set_channel(1);

  if (esp_now_init() != 0) {
    Serial.println("Khoi tao ESP-NOW that bai!");
    return;
  }
  esp_now_set_self_role(ESP_NOW_ROLE_COMBO);
  esp_now_register_recv_cb(OnDataRecv);

  Serial.println("\n=== ESP8266 MULTI-NODE RECEIVER SAN SANG ===");
  Serial.print("MAC ESP8266  : ");
  Serial.println(WiFi.macAddress());
  Serial.printf("Kich thuoc goi mong doi: %u bytes | Queue: %d goi\n",
                (unsigned)sizeof(struct_message), RX_QUEUE_SIZE);
}

void loop() {
  if (badPacketLen != 0) {
    uint8_t badLen = badPacketLen;
    badPacketLen = 0;
    Serial.printf("[LOI] Sai kich thuoc goi tin: nhan %u bytes (mong doi %u bytes)\n",
                  badLen, (unsigned)sizeof(struct_message));
  }

  while (qTail != qHead) {
    RxItem item;
    noInterrupts();
    memcpy(&item, (const void *)&rxQueue[qTail], sizeof(RxItem));
    qTail = (qTail + 1) % RX_QUEUE_SIZE;
    interrupts();

    printPacket(item.data, item.mac);
  }
}
