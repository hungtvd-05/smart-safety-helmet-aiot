#!/usr/bin/env python3
"""
Tạo bộ dataset chuẩn hóa ở tần số 50 Hz từ dữ liệu gốc 100 Hz thu bằng ESP32-S3 + BMI160.

Các bước xử lý chuẩn DSP:
1. Đọc metadata header (# label, subtype, subject, fs_hz, acc_lsb_per_g, gyr_lsb_per_dps, mount_flip_x, ...)
2. Tự động lọc mẫu lỗi tĩnh trong thư mục fall (Max |a| < 1.5g) -> chuyển sang thư mục static/
3. Áp dụng lật trục mount_flip_x (ay, az, gy, gz đổi dấu) nếu mount_flip_x=1
4. Quy đổi từ raw_lsb sang đơn vị vật lý chuẩn:
   - Gia tốc (ax, ay, az): m/s^2  (raw / acc_lsb * 9.80665)
   - Con quay (gx, gy, gz): rad/s  (raw / gyr_lsb * pi / 180)
5. Downsample chuẩn 100 Hz -> 50 Hz:
   - Lọc thông thấp chống răng cưa Butterworth bậc 4, cutoff = 20 Hz (zero-phase sosfiltfilt)
   - Lấy mẫu decimate 2:1 ([::2])
6. Lưu toàn bộ dataset 50 Hz sạch vào thư mục dataset_50hz/ với 2 nhãn gốc:
   - fall/      (các file ngã hợp lệ, mỗi file 150 mẫu = 3.0s @ 50Hz)
   - non_fall/  (walk, run, other_bend, static)
"""

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

G_TO_MS2 = 9.80665
DEG_TO_RAD = math.pi / 180.0
TARGET_FS = 50


def parse_header(filepath: Path) -> dict:
    meta = {}
    with filepath.open("r", encoding="utf-8", errors="replace") as fp:
        first = fp.readline().strip()
        if first.startswith("#"):
            for item in first[1:].split(","):
                if "=" in item:
                    k, v = item.split("=", 1)
                    meta[k.strip()] = v.strip()
    return meta


def downsample_100_to_50(data: np.ndarray, src_fs: float = 100.0) -> np.ndarray:
    """
    Downsample từ 100 Hz -> 50 Hz có lọc chống răng cưa (Anti-Aliasing).
    Dùng Butterworth bậc 4, cutoff = 20 Hz (< Nyquist mới là 25 Hz), zero-phase sosfiltfilt
    để không làm trễ pha đỉnh va chạm, rồi decimate 2:1.
    """
    if abs(src_fs - TARGET_FS) < 1.0:
        return data.copy()

    decim = int(round(src_fs / TARGET_FS))
    if decim <= 1:
        return data.copy()

    # Cutoff 20 Hz cho target 50 Hz (Nyquist = 25 Hz)
    cutoff_hz = min(20.0, 0.4 * TARGET_FS)
    sos = butter(N=4, Wn=cutoff_hz, btype="low", fs=src_fs, output="sos")

    if len(data) > 27:
        filtered = sosfiltfilt(sos, data, axis=0)
    else:
        filtered = data

    return filtered[::decim]


def process_file(filepath: Path, out_root: Path) -> dict:
    meta = parse_header(filepath)
    df = pd.read_csv(filepath, comment="#")

    req_cols = ["ax", "ay", "az", "gx", "gy", "gz"]
    for c in req_cols:
        if c not in df.columns:
            raise ValueError(f"Thiếu cột {c} trong {filepath.name}")

    acc_lsb = float(meta.get("acc_lsb_per_g", 2048.0))
    gyr_lsb = float(meta.get("gyr_lsb_per_dps", 16.384))
    is_raw = meta.get("units", "raw_lsb") == "raw_lsb"
    flip_x = int(meta.get("mount_flip_x", 0))
    src_fs = float(meta.get("fs_hz", 100.0))

    raw = df[req_cols].values.astype(np.float64)

    # Quy đổi đơn vị chuẩn: m/s^2 và rad/s
    if is_raw:
        raw[:, 0:3] = (raw[:, 0:3] / acc_lsb) * G_TO_MS2
        raw[:, 3:6] = (raw[:, 3:6] / gyr_lsb) * DEG_TO_RAD

    # Áp dụng lật trục mount_flip_x = 1 (đảo dấu Y, Z cho cả accel & gyro)
    if flip_x == 1:
        raw[:, 1] = -raw[:, 1]
        raw[:, 2] = -raw[:, 2]
        raw[:, 4] = -raw[:, 4]
        raw[:, 5] = -raw[:, 5]

    # Downsample 100 Hz -> 50 Hz
    data_50 = downsample_100_to_50(raw, src_fs=src_fs)

    # Tính độ lớn vector tổng gia tốc (g) và vận tốc góc (dps) sau downsample
    acc_mag_g = np.linalg.norm(data_50[:, 0:3], axis=1) / G_TO_MS2
    gyr_mag_dps = np.linalg.norm(data_50[:, 3:6], axis=1) / DEG_TO_RAD
    min_a_g = float(np.min(acc_mag_g))
    max_a_g = float(np.max(acc_mag_g))
    max_g_dps = float(np.max(gyr_mag_dps))
    peak_idx_50 = int(np.argmax(acc_mag_g))

    src_cat = filepath.parent.name
    subtype = meta.get("subtype", "unknown")
    subject = meta.get("subject", "NA")
    trig_src = int(meta["trigger_index"]) if "trigger_index" in meta and meta["trigger_index"].isdigit() else -1
    trig_50 = trig_src // int(round(src_fs / TARGET_FS)) if trig_src >= 0 else -1

    # Phân loại 2 nhãn sạch: fall vs non_fall
    reassigned_reason = ""
    if src_cat == "fall":
        if max_a_g < 1.5:
            # Mẫu tĩnh lỗi (ví dụ fall_forward_W01_0001, 0002) -> tách sang non_fall/static
            binary_label = "non_fall"
            activity_group = "static"
            reassigned_reason = f"max_a={max_a_g:.2f}g < 1.5g (chuyển từ fall sang non_fall/static)"
        else:
            binary_label = "fall"
            activity_group = f"fall_{subtype}"
    else:
        binary_label = "non_fall"
        activity_group = f"{src_cat}_{subtype}"

    # Lưu CSV 50 Hz sạch
    out_dir = out_root / binary_label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = filepath.name if not reassigned_reason else f"static_from_{filepath.name}"
    out_path = out_dir / out_name

    n_rows = len(data_50)
    out_df = pd.DataFrame(
        {
            "n": np.arange(n_rows, dtype=np.int32),
            "t_ms": (np.arange(n_rows, dtype=np.int32) * int(1000 / TARGET_FS)),
            "ax": np.round(data_50[:, 0], 5),
            "ay": np.round(data_50[:, 1], 5),
            "az": np.round(data_50[:, 2], 5),
            "gx": np.round(data_50[:, 3], 5),
            "gy": np.round(data_50[:, 4], 5),
            "gz": np.round(data_50[:, 5], 5),
            "label": binary_label,
        }
    )

    header_comment = (
        f"# label={binary_label},activity={activity_group},subtype={subtype},subject={subject},"
        f"fs_hz={TARGET_FS},units=ms2_rads,mount_flip_applied={flip_x},"
        f"trigger_index={trig_50},peak_index={peak_idx_50},samples={n_rows}\n"
    )
    with out_path.open("w", encoding="utf-8") as fp:
        fp.write(header_comment)
        out_df.to_csv(fp, index=False)

    return {
        "src_file": str(filepath.name),
        "out_file": str(out_path.relative_to(out_root)),
        "binary_label": binary_label,
        "activity_group": activity_group,
        "subtype": subtype,
        "subject": subject,
        "samples_50hz": n_rows,
        "duration_s": round(n_rows / TARGET_FS, 2),
        "min_a_g": round(min_a_g, 3),
        "max_a_g": round(max_a_g, 3),
        "max_g_dps": round(max_g_dps, 1),
        "trigger_index_50hz": trig_50,
        "peak_index_50hz": peak_idx_50,
        "reassigned": reassigned_reason,
    }


def main():
    ml_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Chuyển đổi & chuẩn hóa dataset IMU sang 50 Hz")
    parser.add_argument("--src", type=Path, default=ml_dir / "datasets" / "raw_100hz", help="Thư mục dataset gốc 100 Hz")
    parser.add_argument("--out", type=Path, default=ml_dir / "datasets" / "processed_50hz", help="Thư mục xuất dataset 50 Hz")
    args = parser.parse_args()

    csv_files = sorted(Path(p) for p in glob.glob(str(args.src / "**" / "*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy file CSV nào trong {args.src}")

    # Xóa sạch file cũ trong out nếu có để đảm bảo đồng nhất
    if args.out.exists():
        for old_csv in args.out.rglob("*.csv"):
            old_csv.unlink()

    records = []
    for f in csv_files:
        rec = process_file(f, args.out)
        records.append(rec)

    # Thống kê tổng hợp
    summary = {
        "target_fs_hz": TARGET_FS,
        "units": {"acc": "m/s^2", "gyro": "rad/s"},
        "mount_flip_x_applied": True,
        "total_files": len(records),
        "by_binary_label": {},
        "by_activity_group": {},
        "reassigned_files": [r for r in records if r["reassigned"]],
        "files": records,
    }

    for r in records:
        bl = r["binary_label"]
        ag = r["activity_group"]
        summary["by_binary_label"].setdefault(bl, {"files": 0, "samples": 0, "duration_s": 0.0})
        summary["by_binary_label"][bl]["files"] += 1
        summary["by_binary_label"][bl]["samples"] += r["samples_50hz"]
        summary["by_binary_label"][bl]["duration_s"] = round(
            summary["by_binary_label"][bl]["duration_s"] + r["duration_s"], 2
        )

        summary["by_activity_group"].setdefault(ag, {"files": 0, "samples": 0, "duration_s": 0.0})
        summary["by_activity_group"][ag]["files"] += 1
        summary["by_activity_group"][ag]["samples"] += r["samples_50hz"]
        summary["by_activity_group"][ag]["duration_s"] = round(
            summary["by_activity_group"][ag]["duration_s"] + r["duration_s"], 2
        )

    summary_path = args.out / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 78)
    print(f"HOÀN TẤT TẠO DATASET 50 Hz TẠI: {args.out}")
    print("=" * 78)
    for bl, st in summary["by_binary_label"].items():
        print(f"  Nhãn [{bl:8s}]: {st['files']:3d} files | {st['samples']:6d} mẫu | {st['duration_s']:6.1f} giây")
    print("-" * 78)
    for ag, st in sorted(summary["by_activity_group"].items()):
        print(f"    - {ag:16s}: {st['files']:3d} files | {st['samples']:6d} mẫu | {st['duration_s']:6.1f} giây")
    if summary["reassigned_files"]:
        print("-" * 78)
        print("  Các file tĩnh lỗi được tự động lọc khỏi nhãn fall:")
        for rf in summary["reassigned_files"]:
            print(f"    * {rf['src_file']} -> {rf['out_file']} ({rf['reassigned']})")
    print("=" * 78)


if __name__ == "__main__":
    main()
