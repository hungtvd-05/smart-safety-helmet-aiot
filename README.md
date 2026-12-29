# Smart Safety Helmet — Edge AIoT Fall Detection System (IMU + TinyML)

![Platform](https://img.shields.io/badge/MCU-ESP32--S3%20%7C%20ESP8266-0F294A?style=flat-square)
![TinyML](https://img.shields.io/badge/TinyML-TFLite%20Micro%20INT8%20(14.49%20KB)-059669?style=flat-square)
![Wireless](https://img.shields.io/badge/Protocol-ESP--NOW%20(41B%20%7C%20%3C5ms)-D97706?style=flat-square)
![Mobile](https://img.shields.io/badge/Mobile-Android%20Kotlin%20(BLE%20GATT)-7C3AED?style=flat-square)
![Hardware](https://img.shields.io/badge/Hardware-KiCad%201--Layer%20PCB-1D4ED8?style=flat-square)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Leaflet.js-DC2626?style=flat-square)

An end-to-end, **100% offline Edge AIoT Smart Safety Helmet** designed for construction and industrial workers. The system runs a quantized **1D-CNN TinyML model (`FallNet_Tiny_50Hz`)** directly on an **ESP32-S3** to detect falls in real time, monitors helmet temperature/humidity (`SHT40`), battery state (`INA219`), and GPS/BDS location (`ATGM336H`), provides local PWM alarm + SOS/Cancel physical controls, and streams 41-byte binary packets via **ESP-NOW** to an **ESP8266 multi-node gateway** and a **Streamlit + Leaflet.js real-time monitoring dashboard**.

<p align="center">
  <img src="docs/images/helmet_prototype.jpg" alt="Assembled Smart Safety Helmet Prototype" width="560" />
  <br/>
  <em>Assembled Smart Safety Helmet prototype: ESP32-S3 + custom 1-layer KiCad PCB + BMI160/SHT40/INA219/ATGM336H housed in a 3D-printed PETG enclosure.</em>
</p>

---

## System Architecture (3-Tier Offline AIoT)

```mermaid
flowchart LR
    subgraph T1["Tier 1: Edge Node — Smart Helmet (ESP32-S3 Dual-Core)"]
        IMU["Bosch BMI160 (6-axis)<br/>FSPI 5 MHz · FIFO 50 Hz"]
        ENV["SHT40 (0x44) & INA219 (0x40)<br/>I2C 400 kHz · Temp/Hum/Battery"]
        GPS["ATGM336H GNSS<br/>UART1 9600 bps · GPS/BDS"]
        UI["PWM Buzzer (GPIO14)<br/>SOS (GPIO9) & Cancel (GPIO10)"]
        AI["FallNet_Tiny_50Hz (INT8)<br/>14.49 KB Flash · 32 KB Arena<br/>Gate 14 m/s² + 2-Hit Confirm"]
        IMU --> AI
        ENV --> AI
        GPS --> AI
        AI --> UI
    end

    subgraph T2["Tier 2: Multi-Node Gateway (ESP8266)"]
        GW["ESP-NOW Receiver (Ch. 1)<br/>8-Slot Ring Queue + Auto-ACK<br/>USB Serial JSON (115200 bps)"]
    end

    subgraph T3["Tier 3: Workstation Dashboard (Python)"]
        HUB["TelemetryHub (Thread-Safe)<br/>USB Serial + REST API :5050"]
        WEB["Streamlit + Leaflet.js (:8501)<br/>Live Map · Red Radar Alert · Event Log"]
        HUB --> WEB
    end

    T1 -- "ESP-NOW Unicast<br/>41-Byte Packed Struct (<5 ms)" --> T2
    T2 -- "USB Serial JSON" --> T3
```

---

## Key Technical Highlights

| Subsystem | Technical Specification & Verified Metrics |
| :--- | :--- |
| **Hardware (KiCad PCB)** | Custom single-layer PCB (`Bottom Cu` + full GND plane), `Mini560` DC-DC buck + `100 µF` decoupling, shared FSPI bus (`BMI160` + `MicroSD`), I2C (`SHT40`, `INA219`), UART1 (`ATGM336H`), LEDC PWM buzzer & EXTI buttons. |
| **Data Acquisition Pipeline** | Custom **Android Kotlin BLE GATT app** + **ESP32-S3 Dual-Core firmware**: Core 1 samples BMI160 at `100 Hz` (Raw LSB) into RAM/PSRAM ring buffer (`1.0s` pre-impact + `2.0s` post-impact), flushing to MicroSD after recording to eliminate SPI bus contention. |
| **DSP & Dataset (110 CSVs)** | Self-collected across 4 subjects (`W01–W04`): **101 fall clips** (`58` forward, `43` backward) & **9 long ADL sessions** (`walk`, `run`, `bend`, `lie`, `stumble`, `static`). Zero-phase 4th-order Butterworth anti-aliasing filter (`fc = 20 Hz`) + `2:1` decimation to **`50 Hz`**. |
| **TinyML Model (`FallNet_Tiny_50Hz`)** | Ultra-compact **2,322-parameter 1D-CNN** (`Conv1D 8→16→24` + `GAP/MaxPool1D(16)` avoiding `REDUCE_MAX INT8`), trained for **15 epochs** (zero data leakage, physics-aware 3D/Yaw augmentation). Quantized to **TFLite INT8: `14.49 KB` Flash & `32 KB` Tensor Arena**. |
| **Model Accuracy & False-Positive Control** | Independent Test Set (`210` windows, `thr = 0.55`): **FP32 `99.05%` Acc (`100%` Recall)**, **INT8 `98.57%` Acc (`95.24%` Recall, `0.9995` ROC-AUC)**. Dense `100 ms` sliding on unseen ADL tails (`691` windows) with firmware `thr = 0.60` + 2-hit confirmation: **`0 / 691` false alarms (`0.00%` FPR)**. |
| **Wireless & Real-Time UI** | **41-byte `__attribute__((packed))` ESP-NOW** payload (`< 5 ms`, Hardware Auto-ACK, 3s alert repeat), 8-slot ring queue on ESP8266 supporting multiple helmets simultaneously, **Streamlit + Leaflet.js** dashboard with auto-zoom red radar alerts, auto-hide offline helmets (`25s`), and HTTP REST API (`:5050`). |

---

## Repository Structure

```text
smart-safety-helmet-aiot/
├── hardware/
│   ├── README.md                          # Power tree, ESP32-S3 pinout table, PCB specs
│   └── kicad/                             # KiCad schematic, 1-layer PCB, custom footprints, Gerbers, BOM
├── firmware/
│   ├── README.md                          # Build/flash guide, Dual-Core tasks, ESP-NOW 41B protocol
│   ├── esp32_s3_data_collector/           # 100 Hz BLE + PSRAM/RAM -> MicroSD dataset collector (.ino)
│   ├── esp32_s3_fall_detection/           # Real-time 50 Hz TFLM INT8 inference + sensors + ESP-NOW (.ino + model_50hz.h)
│   └── esp8266_gateway/                   # Multi-node 8-slot Ring Queue ESP-NOW -> USB Serial JSON (.ino)
├── mobile_app/
│   ├── README.md                          # BLE GATT protocol & Android build guide
│   └── ble_imu_collector/                 # Android Kotlin app (FallLogger_BLE)
├── ml/
│   ├── README.md                          # End-to-end DSP, training, quantization & export guide
│   ├── requirements.txt
│   ├── scripts/
│   │   ├── visualize_dataset.py           # Raw 100 Hz waveform analyzer & interactive HTML exporter
│   │   ├── build_dataset_50hz.py          # DSP cleaning, axis alignment, Butterworth 20 Hz -> 50 Hz
│   │   └── train_fall_50hz.py             # Zero-leakage 15-epoch training, INT8 TFLite & C header export
│   ├── datasets/
│   │   ├── raw_100hz/                     # 110 raw BMI160 CSV files (Raw LSB @ 100 Hz)
│   │   └── processed_50hz/                # Cleaned 50 Hz SI dataset + dataset_summary.json
│   └── artifacts/                         # best_model_50hz.keras, model_50hz.tflite, model_50hz.h, scalers, metrics & plots
├── dashboard/
│   ├── README.md                          # Serial + REST API + Leaflet.js dashboard usage
│   ├── requirements.txt
│   └── app.py                             # Real-time Streamlit monitoring application
└── docs/
    └── images/                            # Hardware prototype photo, training plots & live dashboard screenshots
```

---

## TinyML Training & Evaluation Results (15 Epochs)

| Training Curves (15 Epochs) | Confusion Matrix (TFLite INT8, `thr=0.55`) |
| :---: | :---: |
| ![Training History](docs/images/training_history_50hz.png) | ![Confusion Matrix](docs/images/confusion_matrix_50hz.png) |

![ROC and Precision-Recall Curves](docs/images/roc_pr_curves_50hz.png)

---

## Live Monitoring Dashboard Screenshots

| Normal Operation (Safe) | AI Fall Alert (`FALL`, Red Radar) | Manual Emergency (`SOS` Button) |
| :---: | :---: | :---: |
| ![Normal](docs/images/dashboard_normal.png) | ![Fall Alert](docs/images/dashboard_fall_alert.png) | ![SOS Alert](docs/images/dashboard_sos_alert.png) |

---

## End-to-End Quick Start

### 1. Re-run DSP Preprocessing & TinyML Training (`ml/`)
```bash
pip install -r ml/requirements.txt

# (Optional) Inspect raw 100 Hz recordings in interactive offline HTML dashboard
python3 ml/scripts/visualize_dataset.py --no-open

# 1. Clean raw 100 Hz CSVs -> Butterworth 20 Hz anti-aliasing -> 50 Hz SI dataset
python3 ml/scripts/build_dataset_50hz.py

# 2. Train FallNet_Tiny_50Hz (15 epochs) -> Quantize INT8 -> Export model_50hz.h
python3 ml/scripts/train_fall_50hz.py

# 3. Sync exported C header to ESP32-S3 firmware
cp ml/artifacts/model_50hz.h firmware/esp32_s3_fall_detection/model_50hz.h
```

### 2. Flash Firmware (`firmware/`)
- **Data Collection Mode:** Open `firmware/esp32_s3_data_collector/esp32_s3_data_collector.ino` in Arduino IDE (`ESP32S3 Dev Module`, OPI PSRAM enabled) and pair with `mobile_app/ble_imu_collector`.
- **Deployment Mode (Helmet):** Open `firmware/esp32_s3_fall_detection/esp32_s3_fall_detection.ino` (requires `Chirale_TensorFlowLite`, `Adafruit SHT4x`, `Adafruit INA219`, `TinyGPSPlus`) and flash to ESP32-S3.
- **Gateway (Workstation Receiver):** Open `firmware/esp8266_gateway/esp8266_gateway.ino`, flash to ESP8266 NodeMCU, and connect via USB.

### 3. Launch Real-Time Dashboard (`dashboard/`)
```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```
Open `http://localhost:8501` (built-in Demo buttons allow testing without hardware, or connect `/dev/ttyUSB0` / `COMx` at `115200 bps`, or push telemetry via `POST http://localhost:5050/api/telemetry`).

---

## Git Branch Organization

| Branch | Scope |
| :--- | :--- |
| `main` | Integrated, production-ready repository containing all subsystems |
| `hardware/kicad-pcb` | KiCad schematic, 1-layer PCB layout, custom libraries, Gerbers & BOM |
| `mobile/android-ble-collector` | Android Kotlin BLE GATT application (`FallLogger_BLE`) |
| `ml/tinyml-50hz-pipeline` | Raw/processed BMI160 datasets, DSP scripts, 1D-CNN training & INT8 export |
| `firmware/esp32-esp8266` | ESP32-S3 collector, ESP32-S3 TinyML edge node & ESP8266 multi-node gateway |
| `dashboard/streamlit-leaflet` | Multithreaded Python Streamlit + Leaflet.js live monitoring dashboard |
