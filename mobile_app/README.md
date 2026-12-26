# Android BLE Data Collector App (`FallLogger_BLE`)

Native Android application written in **Kotlin** (`ble_imu_collector/`) for wireless control and labeling of `ESP32-S3 + BMI160` data collection sessions over **Bluetooth Low Energy (BLE GATT)**.

## Features
- Scans and connects to the ESP32-S3 BLE collector peripheral.
- Configures subject ID (`W01`–`W04`), activity label (`fall_forward`, `fall_backward`, `walk`, `run`, `bend`, `lie`, `stumble`), window duration (`3.0s`), and auto-trigger `|a|` threshold (`1.5g – 12.0g`, default `2.5g`).
- Displays live IMU status, MicroSD status, sampling rate, sample count, and elapsed recording time.
- Supports both **auto-triggered fall capture** (buffered in RAM/PSRAM) and **continuous ADL recording**.

## Build
Open `mobile_app/ble_imu_collector/` in **Android Studio** (Gradle wrapper included) and build/deploy to an Android device with BLE permissions enabled.
