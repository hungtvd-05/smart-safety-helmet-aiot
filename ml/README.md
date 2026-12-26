# TinyML Pipeline (`FallNet_Tiny_50Hz` — DSP, Training & INT8 Export)

Complete reproducible pipeline from raw `100 Hz` BMI160 recordings to the deployed `14.49 KB` INT8 C header (`model_50hz.h`).

## Pipeline Steps
```bash
pip install -r ml/requirements.txt

# Step 1: Visual QC & interactive offline waveform report (optional)
python3 ml/scripts/visualize_dataset.py --no-open

# Step 2: DSP Cleaning & Downsampling (100 Hz -> 50 Hz)
# - Auto-separates 2 static fault clips (|a| < 1.5g) to non_fall/static
# - Applies mount_flip_x = 1, converts Raw LSB -> SI (m/s² & rad/s)
# - Zero-phase 4th-order Butterworth low-pass (fc = 20 Hz) + 2:1 decimation
python3 ml/scripts/build_dataset_50hz.py

# Step 3: Zero-Leakage Training (15 epochs) + Full Integer INT8 Quantization
# - File-level split for falls & contiguous block split (128-sample gap) for ADLs
# - Physics-aware 3D (±15°) & vertical Yaw (±180°) augmentation on Train only
# - Exports best_model_50hz.keras, model_50hz.tflite, model_50hz.h, scalers & plots
python3 ml/scripts/train_fall_50hz.py
```

## Model Summary (`artifacts/metrics_50hz.json`)
- **Architecture:** `Conv1D(8, k=5) → Conv1D(16, k=5) → Conv1D(24, k=3) → GAP + MaxPool1D(16) → Dense(2, Softmax)` (**2,322 parameters**).
- **Footprint:** `14.49 KB` TFLite INT8 (`32 KB` Tensor Arena on ESP32-S3).
- **Independent Test Set (`210` windows, `thr = 0.55`):**
  - **Keras FP32:** Accuracy `99.05%` | Precision `91.30%` | Recall `100.00%` (`21/21`) | F1 `0.9545` | ROC-AUC `0.9995`.
  - **TFLite INT8:** Accuracy `98.57%` | Precision `90.91%` | Recall `95.24%` (`20/21`) | Specificity `98.94%` | F1 `0.9302` | ROC-AUC `0.9995`.
