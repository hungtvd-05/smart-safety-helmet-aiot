#!/usr/bin/env python3
"""
Huấn luyện mô hình 1D-CNN phát hiện té ngã (2 nhãn: fall / non-fall) ở tần số 50 Hz
dành cho ESP32-S3 + BMI160 (TensorFlow Lite Micro INT8).

Các cải tiến chính so với pipeline gốc REV_2025:
1. Zero Data Leakage:
   - Chia Train / Val / Test ở mức FILE (stratified theo subtype + subject) cho nhãn fall.
   - Chia theo khối thời gian liên tục có khoảng đệm 1 cửa sổ (2.56s) cho các file ADL dài (walk, run, bend).
   - Validation tách hoàn toàn khỏi Test (không dùng Test làm EarlyStopping/Checkpoint).
2. Tối ưu cho tần số 50 Hz:
   - Cửa sổ 128 mẫu (2.56 giây @ 50 Hz).
   - Kiến trúc 3 tầng Conv1D + BatchNorm + MaxPool1D(2) + (GAP + GMP) cho Receptive Field ~1.1s,
     giữ sắc nét đỉnh va chạm mà vẫn siêu nhẹ (~25 KB sau lượng tử hóa INT8).
3. Physics-Aware Data Augmentation (chỉ trên tập Train):
   - Sửa lỗi thụt lề trong augmentor cũ, bỏ permutation phi vật lý.
   - 3D small-angle rotation (±15°) + Yaw quanh trục thẳng đứng Y (tổng quát sang ngã trái/phải)
     + Scaling + Jittering + Time Warping nhẹ.
   - Bổ sung mẫu static đa góc nghiêng (với mức nhiễu thực của BMI160) vào tập Train.
4. Đánh giá cả Keras FP32 và TFLite INT8 trên tập Test thật 100% chưa từng thấy,
   kèm breakdown theo từng hành vi (fall_forward, fall_backward, walk, run, other_bend, static).
"""

import glob
import json
import math
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, losses, optimizers, regularizers

# ==================== CẤU HÌNH ====================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

ML_DIR = Path(__file__).resolve().parent.parent
DATA_50HZ_DIR = ML_DIR / "datasets" / "processed_50hz"
RESULT_DIR = ML_DIR / "artifacts"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLING_RATE = 50
WINDOW_SIZE = 128        # 2.56 giây @ 50 Hz (lũy thừa của 2 tối ưu cho MaxPool1D)
FEATURE_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
NUM_FEATURES = len(FEATURE_COLS)

# Bước trượt cho các file ADL liên tục
STEP_TRAIN_ADL = 20      # 0.4s
STEP_EVAL_ADL = 25       # 0.5s
GAP_SAMPLES = WINDOW_SIZE  # Đệm chống chồng lấn giữa Train / Val / Test

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3


# ==================== ĐỌC DỮ LIỆU & METADATA ====================
def parse_meta(filepath: Path) -> dict:
    meta = {}
    with filepath.open("r", encoding="utf-8", errors="replace") as fp:
        first = fp.readline().strip()
        if first.startswith("#"):
            for item in first[1:].split(","):
                if "=" in item:
                    k, v = item.split("=", 1)
                    meta[k.strip()] = v.strip()
    return meta


def load_csv_50hz(filepath: Path) -> tuple[np.ndarray, dict]:
    meta = parse_meta(filepath)
    df = pd.read_csv(filepath, comment="#")
    X = df[FEATURE_COLS].values.astype(np.float32)
    return X, meta


def slice_windows(arr: np.ndarray, window_size: int, step: int) -> list[np.ndarray]:
    if len(arr) < window_size:
        return []
    return [arr[i : i + window_size] for i in range(0, len(arr) - window_size + 1, step)]


def extract_fall_windows(arr: np.ndarray, peak_idx: int, mode: str) -> list[np.ndarray]:
    """
    Mỗi file fall 50 Hz dài 150 mẫu (3.0s), peak thường ở ~50..86.
    - mode == 'train': lấy 3 cửa sổ dịch thời gian nhẹ [0:128], [11:139], [22:150]
      (cả 3 đều chắc chắn chứa trọn đỉnh va chạm để model không học thuộc vị trí cố định).
    - mode in ('val', 'test'): lấy 1 cửa sổ căn chuẩn [11:139] (mỗi file = 1 sự kiện đánh giá độc lập).
    """
    n = len(arr)
    if n < WINDOW_SIZE:
        return []
    max_start = n - WINDOW_SIZE
    if mode == "train":
        starts = sorted(set([0, max_start // 2, max_start]))
        windows = []
        for s in starts:
            # Đảm bảo đỉnh va chạm nằm trọn bên trong cửa sổ (cách biên ít nhất 10 mẫu)
            if peak_idx < 0 or (s + 10 <= peak_idx <= s + WINDOW_SIZE - 10):
                windows.append(arr[s : s + WINDOW_SIZE])
        if not windows:
            mid = max(0, min(max_start, peak_idx - WINDOW_SIZE // 2))
            windows.append(arr[mid : mid + WINDOW_SIZE])
        return windows
    else:
        # Căn giữa theo cửa sổ chuẩn (hoặc bao trọn peak)
        s = max_start // 2
        if peak_idx >= 0 and not (s + 10 <= peak_idx <= s + WINDOW_SIZE - 10):
            s = max(0, min(max_start, peak_idx - WINDOW_SIZE // 2))
        return [arr[s : s + WINDOW_SIZE]]


def generate_synthetic_static_windows(n_windows: int, seed: int = 42) -> np.ndarray:
    """
    Tạo cửa sổ tĩnh (đứng yên / ngồi yên / nằm nghiêng / nằm ngửa / đặt trên bàn)
    với đặc tính nhiễu thực tế đo được từ BMI160 (acc_std ~ 0.04 m/s^2, gyro_std ~ 0.015 rad/s).
    Giúp model không báo nhầm khi người đeo đang ở tư thế nằm/ngồi yên ở mọi góc độ.
    """
    rng = np.random.default_rng(seed)
    windows = np.zeros((n_windows, WINDOW_SIZE, NUM_FEATURES), dtype=np.float32)
    for i in range(n_windows):
        # 50% tư thế đứng/ngồi chuẩn (trọng lực quanh trục -Y giống thiết bị thật), 50% tư thế nằm/nghiêng ngẫu nhiên 3D
        if i % 2 == 0:
            v = np.array([rng.normal(0, 0.25), -1.0, rng.normal(0, 0.25)], dtype=np.float64)
        else:
            v = rng.normal(0.0, 1.0, size=3)
        v = v / (np.linalg.norm(v) + 1e-8)
        g_mag = rng.uniform(9.65, 9.95)
        gravity = v * g_mag

        # Nhiễu cảm biến + dao động thở/rung nhẹ
        t = np.linspace(0, WINDOW_SIZE / SAMPLING_RATE, WINDOW_SIZE)
        breath = 0.08 * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * t + rng.uniform(0, 2 * np.pi))[:, None]
        acc_noise = rng.normal(0.0, rng.uniform(0.03, 0.12), size=(WINDOW_SIZE, 3))
        gyr_bias = rng.normal(0.0, 0.01, size=(1, 3))
        gyr_noise = rng.normal(0.0, rng.uniform(0.01, 0.05), size=(WINDOW_SIZE, 3))

        windows[i, :, 0:3] = gravity[None, :] + breath * v[None, :] + acc_noise
        windows[i, :, 3:6] = gyr_bias + gyr_noise
    return windows


# ==================== PHYSICS-AWARE AUGMENTATION ====================
def rotation_matrix_3d(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Ma trận xoay 3D đồng nhất cho cả vector gia tốc và vận tốc góc."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Ry @ Rx


def augment_window(x: np.ndarray, rng: np.random.Generator, is_fall: bool) -> np.ndarray:
    """
    Tăng cường dữ liệu bảo toàn quy luật vật lý của cảm biến BMI160 (trục đứng là Y):
    - Xoay 3D góc nhỏ (roll/pitch ±15°) mô phỏng sai lệch góc gắn thiết bị.
    - Với fall: kết hợp xoay Yaw quanh trục đứng Y (±180°) để tổng quát hóa sang ngã trái/phải/chéo!
    - Scale biên độ nhẹ (±12%), Jittering nhiễu cảm biến, Time Warping nhẹ (0.9..1.1).
    """
    out = x.copy()

    # 1. Xoay 3D chuẩn vật lý (cùng ma trận R cho accel và gyro)
    if rng.random() < 0.85:
        roll = math.radians(rng.uniform(-15.0, 15.0))
        pitch = math.radians(rng.uniform(-15.0, 15.0))
        # Trục thẳng đứng thực tế là trục Y -> xoay quanh Y mô phỏng mọi hướng ngã (trước/sau/trái/phải)
        yaw_deg = rng.uniform(-180.0, 180.0) if (is_fall and rng.random() < 0.6) else rng.uniform(-20.0, 20.0)
        yaw = math.radians(yaw_deg)
        R = rotation_matrix_3d(roll, pitch, yaw)
        out[:, 0:3] = out[:, 0:3] @ R.T
        out[:, 3:6] = out[:, 3:6] @ R.T

    # 2. Scale biên độ nhẹ (mô phỏng lực va chạm/cân nặng khác nhau)
    if rng.random() < 0.7:
        s_acc = rng.uniform(0.88, 1.12)
        s_gyr = rng.uniform(0.85, 1.15)
        out[:, 0:3] *= s_acc
        out[:, 3:6] *= s_gyr

    # 3. Time Warping nhẹ (giãn/nén tốc độ cú ngã 0.90..1.10)
    if rng.random() < 0.5:
        factor = rng.uniform(0.90, 1.10)
        t_orig = np.linspace(0.0, 1.0, WINDOW_SIZE)
        # Warp mượt bằng 3 điểm neo
        mid_warp = np.clip(0.5 * factor, 0.35, 0.65)
        f_t = interp1d([0.0, 0.5, 1.0], [0.0, mid_warp, 1.0], kind="quadratic")
        t_new = np.clip(f_t(t_orig), 0.0, 1.0)
        for c in range(NUM_FEATURES):
            out[:, c] = np.interp(t_new, t_orig, out[:, c])

    # 4. Gaussian Jittering (nhiễu cảm biến)
    if rng.random() < 0.8:
        out[:, 0:3] += rng.normal(0.0, 0.15, size=(WINDOW_SIZE, 3)).astype(np.float32)
        out[:, 3:6] += rng.normal(0.0, 0.05, size=(WINDOW_SIZE, 3)).astype(np.float32)

    return out


# ==================== CHUẨN BỊ TRAIN / VAL / TEST ZERO-LEAKAGE ====================
def build_splits():
    fall_files = sorted((DATA_50HZ_DIR / "fall").glob("*.csv"))
    non_fall_files = sorted((DATA_50HZ_DIR / "non_fall").glob("*.csv"))

    # --- 1. Chia FILE cho nhãn FALL (65% Train / 15% Val / 20% Test, stratified theo subtype + subject) ---
    fall_records = []
    for f in fall_files:
        arr, meta = load_csv_50hz(f)
        strat_key = f"{meta.get('subtype', 'unk')}_{meta.get('subject', 'NA')}"
        fall_records.append((f, arr, meta, strat_key))

    strat_labels = [r[3] for r in fall_records]
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    trainval_idx, test_idx = next(sss1.split(fall_records, strat_labels))

    strat_trainval = [strat_labels[i] for i in trainval_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.1875, random_state=RANDOM_SEED)  # 0.1875 * 0.8 = 0.15
    tr_rel, val_rel = next(sss2.split(trainval_idx, strat_trainval))
    train_idx = [trainval_idx[i] for i in tr_rel]
    val_idx = [trainval_idx[i] for i in val_rel]

    X_tr, y_tr, g_tr = [], [], []
    X_va, y_va, g_va = [], [], []
    X_te, y_te, g_te = [], [], []

    for split_name, idxs, X_dst, y_dst, g_dst in [
        ("train", train_idx, X_tr, y_tr, g_tr),
        ("val", val_idx, X_va, y_va, g_va),
        ("test", test_idx, X_te, y_te, g_te),
    ]:
        for i in idxs:
            f, arr, meta, _ = fall_records[i]
            pk = int(meta.get("peak_index", -1))
            act = meta.get("activity", "fall")
            for w in extract_fall_windows(arr, pk, mode=split_name):
                X_dst.append(w)
                y_dst.append("fall")
                g_dst.append(act)

    print(f"[SPLIT FALL] Files: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
    print(f"[SPLIT FALL] Windows: Train={len(X_tr)}, Val={len(X_va)}, Test={len(X_te)}")

    # --- 2. Chia NON-FALL (Contiguous temporal blocks với khoảng đệm 128 mẫu cho các file dài) ---
    static_real_files = []
    for f in non_fall_files:
        arr, meta = load_csv_50hz(f)
        act = meta.get("activity", "non_fall")
        if act == "static" or len(arr) < 400:
            static_real_files.append((f, arr, meta))
            continue

        n = len(arr)
        tr_end = int(n * 0.64)
        va_start = tr_end + GAP_SAMPLES
        va_end = int(n * 0.80)
        te_start = va_end + GAP_SAMPLES

        tr_wins = slice_windows(arr[:tr_end], WINDOW_SIZE, STEP_TRAIN_ADL)
        va_wins = slice_windows(arr[va_start:va_end], WINDOW_SIZE, STEP_EVAL_ADL)
        te_wins = slice_windows(arr[te_start:], WINDOW_SIZE, STEP_EVAL_ADL)

        for w in tr_wins:
            X_tr.append(w); y_tr.append("non-fall"); g_tr.append(act)
        for w in va_wins:
            X_va.append(w); y_va.append("non-fall"); g_va.append(act)
        for w in te_wins:
            X_te.append(w); y_te.append("non-fall"); g_te.append(act)

        print(f"[SPLIT ADL ] {f.name:28s} ({act:11s}): Train={len(tr_wins):3d}, Val={len(va_wins):2d}, Test={len(te_wins):2d} (gap={GAP_SAMPLES})")

    # 2 file static thật -> 1 vào Train, 1 vào Test
    for k, (f, arr, meta) in enumerate(static_real_files):
        w = arr[(len(arr) - WINDOW_SIZE) // 2 : (len(arr) - WINDOW_SIZE) // 2 + WINDOW_SIZE]
        if k % 2 == 0:
            X_tr.append(w); y_tr.append("non-fall"); g_tr.append("static_real")
        else:
            X_te.append(w); y_te.append("non-fall"); g_te.append("static_real")

    # Bổ sung cửa sổ static tổng hợp (tư thế đứng/ngồi/nằm ở nhiều góc + nhiễu BMI160) CHỈ vào Train & Val (Test 100% dữ liệu thật!)
    syn_tr = generate_synthetic_static_windows(90, seed=RANDOM_SEED)
    for w in syn_tr:
        X_tr.append(w); y_tr.append("non-fall"); g_tr.append("static_synth")
    syn_va = generate_synthetic_static_windows(15, seed=RANDOM_SEED + 1)
    for w in syn_va:
        X_va.append(w); y_va.append("non-fall"); g_va.append("static_synth")

    return (
        np.array(X_tr, dtype=np.float32), np.array(y_tr), np.array(g_tr),
        np.array(X_va, dtype=np.float32), np.array(y_va), np.array(g_va),
        np.array(X_te, dtype=np.float32), np.array(y_te), np.array(g_te),
    )


def apply_training_augmentation(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(RANDOM_SEED)
    X_list = [X_train]
    y_list = [y_train]

    fall_idx = np.where(y_train == "fall")[0]
    nf_idx = np.where(y_train == "non-fall")[0]

    # Augment fall lên ~4x và non-fall lên ~1.6x để cân bằng ~1:1
    n_aug_fall = len(fall_idx) * 3
    n_aug_nf = int(len(nf_idx) * 0.6)

    aug_x, aug_y = [], []
    for _ in range(n_aug_fall):
        idx = rng.choice(fall_idx)
        aug_x.append(augment_window(X_train[idx], rng, is_fall=True))
        aug_y.append("fall")

    for _ in range(n_aug_nf):
        idx = rng.choice(nf_idx)
        aug_x.append(augment_window(X_train[idx], rng, is_fall=False))
        aug_y.append("non-fall")

    X_out = np.concatenate([X_train, np.array(aug_x, dtype=np.float32)], axis=0)
    y_out = np.concatenate([y_train, np.array(aug_y)], axis=0)

    perm = rng.permutation(len(X_out))
    return X_out[perm], y_out[perm]


# ==================== KIẾN TRÚC TINY 1D-CNN 50 Hz CHO ESP32-S3 ====================
def build_cnn_50hz(input_shape=(WINDOW_SIZE, NUM_FEATURES), num_classes=2) -> models.Model:
    """
    Kiến trúc FallNet_Tiny_50Hz siêu gọn (~2.322 tham số, giảm 78% so với bản 10.4k):
    - 3 tầng Conv1D nhẹ (8 -> 16 -> 24 filters) + BatchNorm + ReLU + MaxPool1D(2):
      128 -> 64 -> 32 -> 16 (giữ nguyên Receptive field ~1.1s).
    - Kết hợp GAP + MaxPooling1D(16) (tránh op REDUCE_MAX INT8) -> vector 48 đặc trưng.
    - Loại bỏ tầng Dense ẩn trung gian (giảm mạnh nguy cơ overfitting) + L2 weight decay (1e-3).
    - Chạy cực nhanh & tiêu thụ rất ít SRAM trên ESP32-S3 TFLite Micro INT8 (~12 KB).
    """
    l2_reg = regularizers.l2(1e-3)
    inputs = layers.Input(shape=input_shape, name="imu_input")

    # Block 1 (128 -> 64): 8 filters
    x = layers.Conv1D(8, kernel_size=5, padding="same", use_bias=False, kernel_regularizer=l2_reg)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.15)(x)

    # Block 2 (64 -> 32): 16 filters
    x = layers.Conv1D(16, kernel_size=5, padding="same", use_bias=False, kernel_regularizer=l2_reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.20)(x)

    # Block 3 (32 -> 16): 24 filters
    x = layers.Conv1D(24, kernel_size=3, padding="same", use_bias=False, kernel_regularizer=l2_reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.25)(x)

    # Kết hợp GAP + GMP (24 + 24 = 48 đặc trưng) -> phân loại tuyến tính trực tiếp
    gap = layers.GlobalAveragePooling1D()(x)
    gmp = layers.Reshape((24,))(layers.MaxPooling1D(pool_size=16)(x))
    x = layers.Concatenate()([gap, gmp])

    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(
        num_classes, activation="softmax", kernel_regularizer=l2_reg, name="prob_output"
    )(x)

    return models.Model(inputs=inputs, outputs=outputs, name="FallNet_Tiny_50Hz")


# ==================== TÌM NGƯỠNG TỐI ƯU (MAX-MARGIN) TRÊN VALIDATION ====================
def find_best_threshold(y_val_bin: np.ndarray, p_val_fall: np.ndarray) -> float:
    thrs = np.linspace(0.30, 0.90, 121)
    f1s = np.array([f1_score(y_val_bin, (p_val_fall >= t).astype(int), zero_division=0) for t in thrs])
    max_f1 = float(np.max(f1s))
    # Lấy trung điểm của khoảng threshold đạt F1 cao nhất (tối đa hóa khoảng cách an toàn margin)
    best_thrs = thrs[f1s >= max_f1 - 1e-9]
    mid_thr = float(0.5 * (best_thrs[0] + best_thrs[-1]))
    # Nếu lớp tách hoàn toàn, kiểm tra thêm max-margin giữa max(non-fall) và min(fall)
    nf_max = float(np.max(p_val_fall[y_val_bin == 0])) if np.any(y_val_bin == 0) else 0.0
    f_min = float(np.min(p_val_fall[y_val_bin == 1])) if np.any(y_val_bin == 1) else 1.0
    if f_min > nf_max:
        margin_mid = 0.5 * (nf_max + f_min)
        mid_thr = float(np.clip(margin_mid, 0.55, 0.80))
    return round(mid_thr, 2)


# ==================== CONVERT TFLITE INT8 + C HEADER ====================
def convert_and_verify_tflite(
    model: models.Model,
    X_rep: np.ndarray,
    X_test: np.ndarray,
    scaler: StandardScaler,
    best_threshold: float,
) -> tuple[bytes, np.ndarray]:
    def representative_dataset():
        step = max(1, len(X_rep) // 250)
        for i in range(0, len(X_rep), step):
            yield [X_rep[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32

    tflite_bytes = converter.convert()
    tflite_path = RESULT_DIR / "model_50hz.tflite"
    tflite_path.write_bytes(tflite_bytes)

    # Kiểm thử suy luận thực tế bằng TFLite Interpreter trên toàn bộ tập Test
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    preds_tflite = np.zeros((len(X_test), 2), dtype=np.float32)
    for i in range(len(X_test)):
        interpreter.set_tensor(in_det["index"], X_test[i : i + 1].astype(np.float32))
        interpreter.invoke()
        preds_tflite[i] = interpreter.get_tensor(out_det["index"])[0]

    # Xuất file C header model_50hz.h sẵn sàng cho ESP32-S3
    header_path = RESULT_DIR / "model_50hz.h"
    mean_str = ", ".join(f"{v:.8f}f" for v in scaler.mean_)
    std_str = ", ".join(f"{v:.8f}f" for v in scaler.scale_)

    hex_items = [f"0x{b:02x}" for b in tflite_bytes]
    hex_lines = [", ".join(hex_items[i : i + 12]) for i in range(0, len(hex_items), 12)]
    hex_body = ",\n  ".join(hex_lines)

    header_content = f"""#ifndef MODEL_50HZ_H
#define MODEL_50HZ_H

// Tự động sinh bởi train_fall_50hz.py
// Model: FallNet 1D-CNN 50 Hz (INT8 Quantized, Input/Output Float32)
// Input shape: [1, {WINDOW_SIZE}, {NUM_FEATURES}]  -> [ax, ay, az (m/s^2), gx, gy, gz (rad/s)] (mount_flip_x = 1)
// Output shape: [1, 2] -> [0]: fall, [1]: non-fall

#define MODEL_50HZ_SAMPLE_HZ       {SAMPLING_RATE}
#define MODEL_50HZ_WINDOW_SIZE     {WINDOW_SIZE}
#define MODEL_50HZ_NUM_FEATURES    {NUM_FEATURES}
#define MODEL_50HZ_MOUNT_FLIP_X    1
#define MODEL_50HZ_THRESHOLD       {best_threshold:.2f}f

static const float MODEL_50HZ_SCALER_MEAN[{NUM_FEATURES}] = {{
  {mean_str}
}};

static const float MODEL_50HZ_SCALER_STD[{NUM_FEATURES}] = {{
  {std_str}
}};

alignas(16) const unsigned char model_50hz_tflite[] = {{
  {hex_body}
}};
const unsigned int model_50hz_tflite_len = {len(tflite_bytes)};

#endif // MODEL_50HZ_H
"""
    header_path.write_text(header_content, encoding="utf-8")
    print(f"[TFLITE] Đã lưu {tflite_path.name} ({len(tflite_bytes)/1024:.2f} KB) và {header_path.name}")
    return tflite_bytes, preds_tflite


# ==================== VẼ BIỂU ĐỒ ĐÁNH GIÁ ====================
def save_plots(history, y_test_bin, p_fp32_fall, p_int8_fall, best_thr):
    # 1. Training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(history.history["accuracy"], label="Train Acc", lw=2)
    ax1.plot(history.history["val_accuracy"], label="Val Acc", lw=2)
    ax1.set_title("Accuracy (50 Hz 1D-CNN)")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy"); ax1.grid(True, alpha=0.3); ax1.legend()

    ax2.plot(history.history["loss"], label="Train Loss", lw=2)
    ax2.plot(history.history["val_loss"], label="Val Loss", lw=2)
    ax2.set_title("Loss (Label Smoothing = 0.05)")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss"); ax2.grid(True, alpha=0.3); ax2.legend()
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "training_history_50hz.png", dpi=200)
    plt.close()

    # 2. Confusion Matrix (TFLite INT8 trên tập Test)
    y_pred_int8 = (p_int8_fall >= best_thr).astype(int)
    # 1 = fall, 0 = non-fall -> hiển thị đúng thứ tự ['fall', 'non-fall']
    cm = confusion_matrix(y_test_bin, y_pred_int8, labels=[1, 0])
    cm_norm = cm.astype(np.float32) / np.maximum(1, cm.sum(axis=1, keepdims=True))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay(cm, display_labels=["fall", "non-fall"]).plot(ax=ax1, cmap="Blues", values_format="d")
    ax1.set_title(f"Confusion Matrix (TFLite INT8, thr={best_thr:.2f})")
    ConfusionMatrixDisplay(cm_norm, display_labels=["fall", "non-fall"]).plot(ax=ax2, cmap="YlOrRd", values_format=".1%")
    ax2.set_title("Normalized Confusion Matrix (%)")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "confusion_matrix_50hz.png", dpi=200)
    plt.close()

    # 3. ROC & Precision-Recall Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fpr_f, tpr_f, _ = roc_curve(y_test_bin, p_fp32_fall)
    fpr_q, tpr_q, _ = roc_curve(y_test_bin, p_int8_fall)
    ax1.plot(fpr_f, tpr_f, lw=2, label=f"FP32 (AUC={roc_auc_score(y_test_bin, p_fp32_fall):.4f})")
    ax1.plot(fpr_q, tpr_q, lw=2, ls="--", label=f"INT8 (AUC={roc_auc_score(y_test_bin, p_int8_fall):.4f})")
    ax1.plot([0, 1], [0, 1], "k:", alpha=0.4)
    ax1.set_title("ROC Curve (Test Set)"); ax1.set_xlabel("FPR"); ax1.set_ylabel("TPR"); ax1.grid(True, alpha=0.3); ax1.legend()

    prec_f, rec_f, _ = precision_recall_curve(y_test_bin, p_fp32_fall)
    prec_q, rec_q, _ = precision_recall_curve(y_test_bin, p_int8_fall)
    ax2.plot(rec_f, prec_f, lw=2, label=f"FP32 (AP={average_precision_score(y_test_bin, p_fp32_fall):.4f})")
    ax2.plot(rec_q, prec_q, lw=2, ls="--", label=f"INT8 (AP={average_precision_score(y_test_bin, p_int8_fall):.4f})")
    ax2.set_title("Precision-Recall Curve (Test Set)"); ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.grid(True, alpha=0.3); ax2.legend()
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "roc_pr_curves_50hz.png", dpi=200)
    plt.close()


def main():
    t0 = time.time()
    print("=" * 78)
    print("HUẤN LUYỆN MODEL 1D-CNN 50 Hz (ESP32-S3 + BMI160)")
    print("=" * 78)

    X_tr, y_tr, g_tr, X_va, y_va, g_va, X_te, y_te, g_te = build_splits()

    print("\n--- Phân bố trước Augmentation ---")
    for name, yy in [("Train", y_tr), ("Val  ", y_va), ("Test ", y_te)]:
        u, c = np.unique(yy, return_counts=True)
        print(f"  {name}: " + ", ".join(f"{k}={v}" for k, v in zip(u, c)))

    X_tr_aug, y_tr_aug = apply_training_augmentation(X_tr, y_tr)
    u, c = np.unique(y_tr_aug, return_counts=True)
    print(f"  Train (sau augment): " + ", ".join(f"{k}={v}" for k, v in zip(u, c)))

    # StandardScaler chỉ fit trên tập Train!
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_aug.reshape(-1, NUM_FEATURES)).reshape(X_tr_aug.shape).astype(np.float32)
    X_va_s = scaler.transform(X_va.reshape(-1, NUM_FEATURES)).reshape(X_va.shape).astype(np.float32)
    X_te_s = scaler.transform(X_te.reshape(-1, NUM_FEATURES)).reshape(X_te.shape).astype(np.float32)

    print(f"\n[SCALER] Mean: {np.round(scaler.mean_, 5)}")
    print(f"[SCALER] Std : {np.round(scaler.scale_, 5)}")
    joblib.dump(scaler, RESULT_DIR / "scaler_50hz.pkl")

    # LabelEncoder: 0 = 'fall', 1 = 'non-fall'
    le = LabelEncoder()
    le.fit(["fall", "non-fall"])
    y_tr_e = le.transform(y_tr_aug)
    y_va_e = le.transform(y_va)
    y_te_e = le.transform(y_te)
    joblib.dump(le, RESULT_DIR / "label_encoder_50hz.pkl")

    y_tr_oh = tf.keras.utils.to_categorical(y_tr_e, 2)
    y_va_oh = tf.keras.utils.to_categorical(y_va_e, 2)

    cw_vals = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_e)
    class_weights = {0: float(cw_vals[0]), 1: float(cw_vals[1])}
    print(f"[CLASS WEIGHTS] fall={class_weights[0]:.3f}, non-fall={class_weights[1]:.3f}")

    model = build_cnn_50hz()
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    model.summary()

    cb_list = [
        callbacks.ModelCheckpoint(
            str(RESULT_DIR / "best_model_50hz.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=18,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_tr_s,
        y_tr_oh,
        validation_data=(X_va_s, y_va_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=2,
    )

    # Tìm ngưỡng tối ưu trên tập VALIDATION (không đụng Test!)
    p_val = model.predict(X_va_s, verbose=0)[:, 0]  # index 0 = 'fall'
    y_val_bin = (y_va_e == 0).astype(int)
    best_thr = find_best_threshold(y_val_bin, p_val)
    print(f"\n[THRESHOLD TUNING trên Validation] Best threshold = {best_thr:.2f}")

    # Convert TFLite INT8 & chạy suy luận trên Test
    tflite_bytes, p_te_int8_all = convert_and_verify_tflite(
        model, X_tr_s, X_te_s, scaler, best_thr
    )
    p_te_fp32 = model.predict(X_te_s, verbose=0)[:, 0]
    p_te_int8 = p_te_int8_all[:, 0]
    y_te_bin = (y_te_e == 0).astype(int)

    def eval_block(tag: str, probs: np.ndarray, thr: float) -> dict:
        preds = (probs >= thr).astype(int)
        cm = confusion_matrix(y_te_bin, preds, labels=[1, 0])
        tp, fn, fp, tn = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        res = {
            "threshold": thr,
            "accuracy": round(float(accuracy_score(y_te_bin, preds)), 4),
            "precision_fall": round(float(precision_score(y_te_bin, preds, zero_division=0)), 4),
            "recall_fall": round(float(recall_score(y_te_bin, preds, zero_division=0)), 4),
            "f1_fall": round(float(f1_score(y_te_bin, preds, zero_division=0)), 4),
            "specificity": round(float(tn / max(1, tn + fp)), 4),
            "fpr": round(float(fp / max(1, fp + tn)), 4),
            "roc_auc": round(float(roc_auc_score(y_te_bin, probs)), 4),
            "mcc": round(float(matthews_corrcoef(y_te_bin, preds)), 4),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        }
        print(f"\n=== ĐÁNH GIÁ TEST SET ({tag}, thr={thr:.2f}) ===")
        print(f"  Accuracy    : {res['accuracy']*100:.2f}%")
        print(f"  Precision   : {res['precision_fall']*100:.2f}%  (FP={fp}/{fp+tn}, FPR={res['fpr']*100:.2f}%)")
        print(f"  Recall      : {res['recall_fall']*100:.2f}%  (TP={tp}/{tp+fn}, FN={fn})")
        print(f"  F1-Score    : {res['f1_fall']:.4f} | ROC-AUC: {res['roc_auc']:.4f} | MCC: {res['mcc']:.4f}")
        return res

    res_fp32 = eval_block("Keras FP32", p_te_fp32, best_thr)
    res_int8 = eval_block("TFLite INT8", p_te_int8, best_thr)

    # Phân tích chi tiết theo từng loại hành vi trong tập Test (INT8)
    print("\n=== CHI TIẾT THEO TỪNG HÀNH VI TRÊN TẬP TEST (TFLite INT8) ===")
    preds_int8 = (p_te_int8 >= best_thr).astype(int)
    per_activity = {}
    for act in sorted(np.unique(g_te)):
        mask = g_te == act
        n_act = int(np.sum(mask))
        pred_fall_cnt = int(np.sum(preds_int8[mask] == 1))
        mean_p = float(np.mean(p_te_int8[mask]))
        max_p = float(np.max(p_te_int8[mask]))
        is_fall_grp = act.startswith("fall")
        correct = pred_fall_cnt if is_fall_grp else (n_act - pred_fall_cnt)
        per_activity[act] = {
            "total": n_act,
            "correct": correct,
            "accuracy": round(correct / n_act, 4),
            "mean_prob_fall": round(mean_p, 4),
            "max_prob_fall": round(max_p, 4),
        }
        print(
            f"  {act:16s}: {correct:2d}/{n_act:2d} đúng ({correct/n_act*100:5.1f}%) | "
            f"P(fall) TB={mean_p*100:5.1f}%, Max={max_p*100:5.1f}%"
        )

    save_plots(history, y_te_bin, p_te_fp32, p_te_int8, best_thr)

    metrics_out = {
        "sampling_rate_hz": SAMPLING_RATE,
        "window_size": WINDOW_SIZE,
        "window_duration_s": WINDOW_SIZE / SAMPLING_RATE,
        "tflite_size_kb": round(len(tflite_bytes) / 1024, 2),
        "recommended_threshold": best_thr,
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_std": [float(v) for v in scaler.scale_],
        "test_fp32": res_fp32,
        "test_int8": res_int8,
        "test_per_activity_int8": per_activity,
        "training_time_s": round(time.time() - t0, 1),
    }
    (RESULT_DIR / "metrics_50hz.json").write_text(
        json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n✔ Hoàn tất trong {metrics_out['training_time_s']}s. Kết quả lưu tại: {RESULT_DIR}")


if __name__ == "__main__":
    main()
