# Embedded Firmware (ESP32-S3 & ESP8266)

All three Arduino sketches follow Arduino IDE naming conventions (folder name matches `.ino` filename):

1. **`esp32_s3_data_collector/esp32_s3_data_collector.ino`**
   - Dual-core FreeRTOS acquisition firmware controlled via BLE GATT (`FallLogger_BLE`).
   - **Core 1:** Samples `BMI160` (`±16g`, `±2000°/s`) at `100 Hz` as Raw LSB into RAM/PSRAM (with `1.0s` pre-impact Ring Buffer + `2.0s` post-impact capture triggered at default `|a| ≥ 2.5g`).
   - **Core 0:** Handles BLE GATT commands and flushes buffered CSVs to MicroSD only after recording completes (eliminates SPI bus contention).

2. **`esp32_s3_fall_detection/esp32_s3_fall_detection.ino`** + **`model_50hz.h`**
   - Production Edge AI helmet firmware running **`FallNet_Tiny_50Hz` INT8** (`14.49 KB` Flash, `32 KB` Tensor Arena) via `Chirale_TensorFlowLite`.
   - Reads `BMI160` headerless FIFO at `50 Hz` (`128`-sample / `2.56s` sliding window, `mount_flip_x = 1`, wake-up gate `14.0 m/s²`, inference every `200 ms`, 2-hit confirmation at `P(Fall) ≥ 0.60`).
   - Integrates `SHT40` (`SHT4X_LOW_PRECISION ~1.6 ms`), `INA219` (4-level battery buzzer tones), `ATGM336H` (`TinyGPSPlus`), `GPIO9` SOS hold button, `GPIO10` alarm cancel button, and `ESP-NOW` Channel 1 unicast telemetry (`41-byte` packed struct).

3. **`esp8266_gateway/esp8266_gateway.ino`**
   - Listens on Wi-Fi Channel 1 for `41-byte` `TelemetryPacket` frames from multiple helmets simultaneously using an **8-slot ISR-safe Ring Queue** inside `OnDataRecv()`.
   - Prints `JSON:{...}` lines over USB Serial (`115200 bps`) for the Python Streamlit dashboard.
