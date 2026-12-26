#!/usr/bin/env python3
"""
Trình trực quan hóa & phân tích dao động dữ liệu IMU té ngã (Zero external dependencies).
- Tự động quét tất cả file CSV trong thư mục dataset/
- Đọc metadata header (# label=..., acc_lsb_per_g=..., mount_flip_x=..., trigger_index=..., peak_index=...)
- In bảng tóm tắt dao động ra terminal và cảnh báo mẫu bất thường (ví dụ: mẫu tĩnh)
- Xuất Dashboard HTML tương tác 100% offline (zoom/hover/chồng đồ thị/so sánh toàn bộ file/tải PNG)

Cách chạy:
    python3 visualize_dataset.py
    python3 visualize_dataset.py --dir /home/vien/Arduino/fall_dataset_imu/dataset
    python3 visualize_dataset.py --no-open
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
import webbrowser
from pathlib import Path


def parse_csv_file(filepath: Path, root_dir: Path) -> dict:
    meta = {}
    t_ms, ax, ay, az, gx, gy, gz = [], [], [], [], [], [], []

    with filepath.open("r", encoding="utf-8", errors="replace") as fp:
        first_line = fp.readline()
        if first_line.startswith("#"):
            for part in first_line[1:].strip().split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    meta[k.strip()] = v.strip()
        else:
            fp.seek(0)

        reader = csv.DictReader(fp)
        for row in reader:
            if not row or "ax" not in row or row["ax"] is None:
                continue
            try:
                t_ms.append(int(float(row.get("t_ms", len(t_ms) * 10))))
                ax.append(float(row["ax"]))
                ay.append(float(row["ay"]))
                az.append(float(row["az"]))
                gx.append(float(row["gx"]))
                gy.append(float(row["gy"]))
                gz.append(float(row["gz"]))
            except (ValueError, TypeError):
                continue

    acc_lsb = float(meta.get("acc_lsb_per_g", 2048.0))
    gyr_lsb = float(meta.get("gyr_lsb_per_dps", 16.384))
    is_raw = meta.get("units", "raw_lsb") == "raw_lsb"
    flip_x = int(meta.get("mount_flip_x", 0))
    fs_hz = int(float(meta.get("fs_hz", 100)))
    trig_idx = int(meta["trigger_index"]) if "trigger_index" in meta and meta["trigger_index"].isdigit() else -1
    peak_idx = int(meta["peak_index"]) if "peak_index" in meta and meta["peak_index"].isdigit() else -1

    # Tính nhanh min/max |a| (g) và max |w| (dps) cho thống kê terminal
    if is_raw:
        mags_a = [
            math.sqrt((ax[i] / acc_lsb) ** 2 + (ay[i] / acc_lsb) ** 2 + (az[i] / acc_lsb) ** 2)
            for i in range(len(ax))
        ]
        mags_g = [
            math.sqrt((gx[i] / gyr_lsb) ** 2 + (gy[i] / gyr_lsb) ** 2 + (gz[i] / gyr_lsb) ** 2)
            for i in range(len(gx))
        ]
    else:
        mags_a = [math.sqrt(ax[i] ** 2 + ay[i] ** 2 + az[i] ** 2) for i in range(len(ax))]
        mags_g = [math.sqrt(gx[i] ** 2 + gy[i] ** 2 + gz[i] ** 2) for i in range(len(gx))]

    min_a = min(mags_a) if mags_a else 0.0
    max_a = max(mags_a) if mags_a else 0.0
    max_g = max(mags_g) if mags_g else 0.0
    if peak_idx < 0 and mags_a:
        peak_idx = mags_a.index(max_a)

    rel_path = str(filepath.relative_to(root_dir))
    return {
        "name": filepath.name,
        "rel_path": rel_path,
        "label": meta.get("label", filepath.parent.name),
        "subtype": meta.get("subtype", "unknown"),
        "subject": meta.get("subject", "NA"),
        "fs_hz": fs_hz,
        "is_raw": is_raw,
        "acc_lsb": acc_lsb,
        "gyr_lsb": gyr_lsb,
        "flip_x": flip_x,
        "trig_idx": trig_idx,
        "peak_idx": peak_idx,
        "n": len(t_ms),
        "min_a_g": round(min_a, 3),
        "max_a_g": round(max_a, 3),
        "max_g_dps": round(max_g, 1),
        "suspect_static": max_a < 1.5,
        "t_ms": t_ms,
        "ax": ax,
        "ay": ay,
        "az": az,
        "gx": gx,
        "gy": gy,
        "gz": gz,
    }


def print_terminal_summary(records: list[dict]) -> None:
    print("=" * 102)
    print(f"TỔNG HỢP DATASET IMU ({len(records)} files)")
    print("=" * 102)
    header = (
        f"{'Tên file':30s} | {'Loại':9s} | {'Subj':4s} | {'Mẫu':4s} | "
        f"{'Min |a|':7s} | {'Max |a|':7s} | {'Max |ω|':9s} | {'Ghi chú'}"
    )
    print(header)
    print("-" * 102)

    by_subtype = {}
    static_files = []
    for r in records:
        note = "⚠ MẪU TĨNH / KHÔNG CÓ VA CHẠM" if r["suspect_static"] else "OK"
        if r["suspect_static"]:
            static_files.append(r["name"])
        else:
            by_subtype.setdefault(r["subtype"], []).append(r)

        print(
            f"{r['name']:30s} | {r['subtype']:9s} | {r['subject']:4s} | {r['n']:4d} | "
            f"{r['min_a_g']:6.2f}g | {r['max_a_g']:6.2f}g | {r['max_g_dps']:6.1f}°/s | {note}"
        )

    print("-" * 102)
    for sub, items in sorted(by_subtype.items()):
        min_as = [x["min_a_g"] for x in items]
        max_as = [x["max_a_g"] for x in items]
        max_gs = [x["max_g_dps"] for x in items]
        print(
            f"Nhóm '{sub}' ({len(items)} mẫu hợp lệ): "
            f"Rơi tự do Min|a| = {min(min_as):.2f}..{max(min_as):.2f}g (TB {sum(min_as)/len(min_as):.2f}g) | "
            f"Va chạm Max|a| = {min(max_as):.2f}..{max(max_as):.2f}g (TB {sum(max_as)/len(max_as):.2f}g) | "
            f"Max|ω| TB = {sum(max_gs)/len(max_gs):.1f}°/s"
        )
    if static_files:
        print(f"\n⚠ Phát hiện {len(static_files)} file nghi ngờ tĩnh (Max |a| < 1.5g): {', '.join(static_files)}")
    print("=" * 102)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>IMU Fall Dataset Visualizer</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #162032;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --danger: #f87171;
    --warn: #fbbf24;
    --ok: #34d399;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; color: #f8fafc; }
  .tabs { display: flex; gap: 6px; }
  .tab {
    background: transparent; color: var(--muted); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }
  .tab.active { background: var(--accent); color: #0f172a; border-color: var(--accent); }
  .controls-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 8px 16px; background: var(--panel2); border-bottom: 1px solid var(--border); font-size: 13px;
  }
  select, input[type=text], button.btn {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    padding: 5px 9px; border-radius: 6px; font-size: 13px;
  }
  button.btn { cursor: pointer; font-weight: 600; }
  button.btn:hover { border-color: var(--accent); color: var(--accent); }
  label.chk { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; user-select: none; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

  .workspace { flex: 1; display: flex; min-height: 0; }
  aside {
    width: 300px; min-width: 260px; background: var(--panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; min-height: 0;
  }
  .side-head { padding: 10px; border-bottom: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; }
  .file-list { flex: 1; overflow-y: auto; padding: 6px; }
  .file-item {
    padding: 8px 10px; border-radius: 8px; cursor: pointer; margin-bottom: 4px;
    border: 1px solid transparent; transition: background 0.1s;
  }
  .file-item:hover { background: #263449; }
  .file-item.active { background: #0c4a6e; border-color: var(--accent); }
  .file-name { font-size: 13px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }
  .file-meta { font-size: 11px; color: var(--muted); margin-top: 3px; display: flex; gap: 8px; flex-wrap: wrap; }
  .badge {
    font-size: 10px; padding: 1px 6px; border-radius: 99px; font-weight: 700;
  }
  .b-fwd { background: #1d4ed8; color: #dbeafe; }
  .b-bwd { background: #9a3412; color: #ffedd5; }
  .b-oth { background: #334155; color: #e2e8f0; }
  .b-warn { background: #7f1d1d; color: #fecaca; }

  main { flex: 1; overflow-y: auto; padding: 14px 16px; display: flex; flex-direction: column; gap: 14px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px;
  }
  .card-title { font-size: 14px; font-weight: 700; }
  .canvas-wrap { position: relative; width: 100%; }
  canvas { display: block; width: 100%; border-radius: 6px; background: #0b1220; border: 1px solid #243247; }
  .tooltip {
    position: absolute; pointer-events: none; display: none; z-index: 10;
    background: rgba(15, 23, 42, 0.95); border: 1px solid var(--accent);
    border-radius: 8px; padding: 8px 10px; font-size: 12px; line-height: 1.5;
    box-shadow: 0 4px 16px rgba(0,0,0,0.45); white-space: nowrap;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; background: var(--panel2); }
  tr:hover td { background: #263449; }
  .kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
  .kpi { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .kpi-lbl { font-size: 11px; color: var(--muted); }
  .kpi-val { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .hidden { display: none !important; }
  .hint { font-size: 12px; color: var(--muted); }
</style>
</head>
<body>

<header>
  <h1>📊 IMU Fall Dataset Visualizer</h1>
  <div class="tabs">
    <button class="tab active" data-tab="single">1. Chi tiết từng file</button>
    <button class="tab" data-tab="overlay">2. Chồng đồ thị &amp; Mean ± Std</button>
    <button class="tab" data-tab="overview">3. Tổng quan dao động tất cả file</button>
  </div>
  <div class="hint">Phím ↑ / ↓ để chuyển nhanh file</div>
</header>

<div class="controls-bar">
  <label>Đơn vị:
    <select id="unitSel">
      <option value="gdps" selected>g &amp; °/s (Trực quan)</option>
      <option value="si">m/s² &amp; rad/s (Chuẩn Model AI)</option>
      <option value="raw">Raw LSB (Giá trị gốc)</option>
    </select>
  </label>
  <label class="chk"><input type="checkbox" id="flipChk" checked> Áp dụng mount_flip_x (lật Y, Z)</label>
  <span style="color:var(--border)">|</span>
  <span>Trục hiển thị:</span>
  <label class="chk"><input type="checkbox" class="axChk" value="x" checked><span class="dot" style="background:#ef4444"></span> X</label>
  <label class="chk"><input type="checkbox" class="axChk" value="y" checked><span class="dot" style="background:#22c55e"></span> Y</label>
  <label class="chk"><input type="checkbox" class="axChk" value="z" checked><span class="dot" style="background:#3b82f6"></span> Z</label>
  <label class="chk"><input type="checkbox" class="axChk" value="mag" checked><span class="dot" style="background:#facc15"></span> Độ lớn |v|</label>
  <span style="color:var(--border)">|</span>
  <label class="chk"><input type="checkbox" id="markerChk" checked> Hiện vạch Trigger / Peak</label>
</div>

<div class="workspace">
  <aside>
    <div class="side-head">
      <select id="subtypeFilter"></select>
      <input type="text" id="searchBox" placeholder="Tìm tên file...">
      <div class="hint" id="fileCountInfo"></div>
    </div>
    <div class="file-list" id="fileList"></div>
  </aside>

  <main>
    <!-- TAB 1: SINGLE FILE -->
    <div id="tab-single">
      <div class="kpi-row" id="singleKpis" style="margin-bottom:14px"></div>

      <div class="card" style="margin-bottom:14px">
        <div class="card-head">
          <div class="card-title" id="accTitle">Gia tốc kế (Accelerometer)</div>
          <button class="btn" onclick="exportCanvas('accCanvas', 'acc')">💾 Tải PNG</button>
        </div>
        <div class="canvas-wrap">
          <canvas id="accCanvas" height="260"></canvas>
          <div class="tooltip" id="accTip"></div>
        </div>
      </div>

      <div class="card" style="margin-bottom:14px">
        <div class="card-head">
          <div class="card-title" id="gyrTitle">Con quay hồi chuyển (Gyroscope)</div>
          <button class="btn" onclick="exportCanvas('gyrCanvas', 'gyr')">💾 Tải PNG</button>
        </div>
        <div class="canvas-wrap">
          <canvas id="gyrCanvas" height="260"></canvas>
          <div class="tooltip" id="gyrTip"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">Bảng thống kê mức độ dao động từng trục (Min, Max, Biên độ Peak-to-Peak, Std)</div>
        </div>
        <div style="overflow-x:auto">
          <table id="statsTable">
            <thead>
              <tr>
                <th>Trục</th><th>Đơn vị</th><th>Min</th><th>Max</th><th>Biên độ (Max - Min)</th><th>Mean</th><th>Std (Độ lệch chuẩn)</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- TAB 2: OVERLAY -->
    <div id="tab-overlay" class="hidden">
      <div class="card" style="margin-bottom:14px">
        <div class="card-head">
          <div class="card-title">Chồng đồ thị nhiều mẫu (So sánh hình dạng &amp; độ lệch chuẩn dao động)</div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
            <label>Kênh:
              <select id="ovChannel">
                <option value="amag" selected>|a| (Tổng gia tốc)</option>
                <option value="ax">ax</option>
                <option value="ay">ay</option>
                <option value="az">az</option>
                <option value="gmag">|ω| (Tổng vận tốc góc)</option>
                <option value="gx">gx</option>
                <option value="gy">gy</option>
                <option value="gz">gz</option>
              </select>
            </label>
            <label>Căn chỉnh:
              <select id="ovAlign">
                <option value="raw">Theo thời gian gốc (0..3s)</option>
                <option value="peak" selected>Căn giữa theo đỉnh Peak (t=0)</option>
                <option value="trig">Căn giữa theo Trigger (t=0)</option>
              </select>
            </label>
            <label class="chk"><input type="checkbox" id="ovHideStatic" checked> Ẩn mẫu tĩnh lỗi</label>
            <label class="chk"><input type="checkbox" id="ovShowIndiv" checked> Hiện từng file</label>
            <button class="btn" onclick="exportCanvas('ovCanvas', 'overlay')">💾 Tải PNG</button>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="ovCanvas" height="400"></canvas>
        </div>
        <div class="hint" style="margin-top:8px" id="ovLegend"></div>
      </div>
    </div>

    <!-- TAB 3: OVERVIEW -->
    <div id="tab-overview" class="hidden">
      <div class="card" style="margin-bottom:14px">
        <div class="card-head">
          <div class="card-title">So sánh biên độ dao động toàn bộ các file (Click vào cột để xem chi tiết file đó)</div>
          <div style="display:flex;gap:8px;align-items:center">
            <label>Chỉ số:
              <select id="barMetric">
                <option value="max_a" selected>Max |a| (Đỉnh va chạm)</option>
                <option value="min_a">Min |a| (Đáy rơi tự do)</option>
                <option value="p2p_a">Biên độ dao động |a| (Max - Min)</option>
                <option value="max_g">Max |ω| (Đỉnh vận tốc góc)</option>
                <option value="p2p_ax">Biên độ trục ax (Max - Min)</option>
                <option value="p2p_ay">Biên độ trục ay (Max - Min)</option>
                <option value="p2p_az">Biên độ trục az (Max - Min)</option>
              </select>
            </label>
            <button class="btn" onclick="exportCanvas('barCanvas', 'overview')">💾 Tải PNG</button>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="barCanvas" height="360"></canvas>
          <div class="tooltip" id="barTip"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head"><div class="card-title" id="overviewTableTitle">Bảng tổng hợp biên độ dao động</div></div>
        <div style="overflow-x:auto">
          <table id="overviewTable">
            <thead>
              <tr>
                <th>File</th><th>Loại</th><th>Min |a|</th><th>Max |a|</th>
                <th>Δax</th><th>Δay</th><th>Δaz</th><th>Max |ω|</th><th>Trạng thái</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>
  </main>
</div>

<script>
const RECORDS = __DATA_JSON__;

const COLORS = {
  x: '#ef4444',
  y: '#22c55e',
  z: '#3b82f6',
  mag: '#facc15',
  forward: '#38bdf8',
  backward: '#fb923c',
  other: '#a78bfa'
};

let currentIdx = 0;
let filteredIndices = RECORDS.map((_, i) => i);
let activeTab = 'single';
let barRects = [];

const $ = id => document.getElementById(id);

function getSettings() {
  const unit = $('unitSel').value;
  const flip = $('flipChk').checked;
  const axes = new Set([...document.querySelectorAll('.axChk:checked')].map(el => el.value));
  const showMarkers = $('markerChk').checked;
  return { unit, flip, axes, showMarkers };
}

function unitLabels(unit) {
  if (unit === 'gdps') return { acc: 'g', gyr: '°/s' };
  if (unit === 'si')   return { acc: 'm/s²', gyr: 'rad/s' };
  return { acc: 'LSB', gyr: 'LSB' };
}

function convertRecord(rec, unit, applyFlip) {
  const n = rec.n;
  const ax = new Float64Array(n), ay = new Float64Array(n), az = new Float64Array(n);
  const gx = new Float64Array(n), gy = new Float64Array(n), gz = new Float64Array(n);
  const amag = new Float64Array(n), gmag = new Float64Array(n);

  let aScale = 1, gScale = 1;
  if (rec.is_raw) {
    if (unit === 'gdps') { aScale = 1 / rec.acc_lsb; gScale = 1 / rec.gyr_lsb; }
    else if (unit === 'si') { aScale = 9.80665 / rec.acc_lsb; gScale = (Math.PI / 180) / rec.gyr_lsb; }
  } else {
    if (unit === 'si') { aScale = 9.80665; gScale = Math.PI / 180; }
    else if (unit === 'raw') { aScale = rec.acc_lsb; gScale = rec.gyr_lsb; }
  }
  const f = (applyFlip && rec.flip_x === 1) ? -1 : 1;

  for (let i = 0; i < n; i++) {
    const _ax = rec.ax[i] * aScale;
    const _ay = rec.ay[i] * aScale * f;
    const _az = rec.az[i] * aScale * f;
    const _gx = rec.gx[i] * gScale;
    const _gy = rec.gy[i] * gScale * f;
    const _gz = rec.gz[i] * gScale * f;
    ax[i] = _ax; ay[i] = _ay; az[i] = _az;
    gx[i] = _gx; gy[i] = _gy; gz[i] = _gz;
    amag[i] = Math.hypot(_ax, _ay, _az);
    gmag[i] = Math.hypot(_gx, _gy, _gz);
  }
  return { t_ms: rec.t_ms, ax, ay, az, amag, gx, gy, gz, gmag };
}

function calcStats(arr) {
  let mn = Infinity, mx = -Infinity, sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    sum += v;
  }
  const mean = sum / arr.length;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) { const d = arr[i] - mean; sq += d * d; }
  const std = Math.sqrt(sq / arr.length);
  return { min: mn, max: mx, p2p: mx - mn, mean, std };
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.floor(rect.width));
  const h = parseInt(canvas.getAttribute('height'), 10);
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawLineChart(canvas, tArr, seriesList, opts) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 58, r: 18, t: 18, b: 30 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, w, h);

  if (!seriesList.length || !tArr.length) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '13px system-ui';
    ctx.fillText('Hãy chọn ít nhất 1 trục để hiển thị', pad.l + 10, pad.t + 30);
    return null;
  }

  let ymin = Infinity, ymax = -Infinity;
  for (const s of seriesList) {
    for (let i = 0; i < s.data.length; i++) {
      const v = s.data[i];
      if (v < ymin) ymin = v;
      if (v > ymax) ymax = v;
    }
  }
  if (ymin === ymax) { ymin -= 1; ymax += 1; }
  const yPad = (ymax - ymin) * 0.08;
  ymin -= yPad; ymax += yPad;

  const tMin = tArr[0], tMax = tArr[tArr.length - 1] || 1;
  const xOf = t => pad.l + ((t - tMin) / (tMax - tMin)) * pw;
  const yOf = v => pad.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

  // Grid ngang + nhãn trục Y
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px system-ui';
  ctx.textAlign = 'right';
  const yTicks = 6;
  for (let i = 0; i <= yTicks; i++) {
    const v = ymin + (ymax - ymin) * (i / yTicks);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2), pad.l - 6, y + 4);
  }

  // Đường zero
  if (ymin < 0 && ymax > 0) {
    ctx.strokeStyle = '#475569';
    ctx.beginPath(); ctx.moveTo(pad.l, yOf(0)); ctx.lineTo(w - pad.r, yOf(0)); ctx.stroke();
  }

  // Đường tham chiếu (ví dụ 2.5g)
  if (opts.refLines) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    for (const rl of opts.refLines) {
      if (rl.val >= ymin && rl.val <= ymax) {
        const y = yOf(rl.val);
        ctx.strokeStyle = rl.color;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = rl.color;
        ctx.textAlign = 'left';
        ctx.fillText(rl.label, pad.l + 4, y - 4);
      }
    }
    ctx.restore();
  }

  // Grid dọc + nhãn trục X (giây)
  ctx.textAlign = 'center';
  ctx.fillStyle = '#94a3b8';
  const xTicks = 6;
  for (let i = 0; i <= xTicks; i++) {
    const t = tMin + (tMax - tMin) * (i / xTicks);
    const x = xOf(t);
    ctx.strokeStyle = '#1e293b';
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    ctx.fillText((t / 1000).toFixed(2) + 's', x, h - 10);
  }

  // Vẽ các đường dữ liệu
  for (const s of seriesList) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.6;
    ctx.beginPath();
    for (let i = 0; i < s.data.length; i++) {
      const x = xOf(tArr[i]);
      const y = yOf(s.data[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Vạch Trigger & Peak
  if (opts.markers) {
    ctx.save();
    ctx.setLineDash([5, 4]);
    for (const m of opts.markers) {
      if (m.idx >= 0 && m.idx < tArr.length) {
        const x = xOf(tArr[m.idx]);
        ctx.strokeStyle = m.color;
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
        ctx.fillStyle = m.color;
        ctx.textAlign = 'left';
        ctx.font = 'bold 11px system-ui';
        ctx.fillText(m.label, Math.min(x + 4, w - 90), pad.t + m.yOffset);
      }
    }
    ctx.restore();
  }

  // Crosshair khi hover
  if (opts.hoverIdx != null && opts.hoverIdx >= 0 && opts.hoverIdx < tArr.length) {
    const x = xOf(tArr[opts.hoverIdx]);
    ctx.save();
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    for (const s of seriesList) {
      const y = yOf(s.data[opts.hoverIdx]);
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  }

  return { pad, pw, ph, tMin, tMax, xOf, yOf };
}

let lastSingleDraw = null;
let hoverSampleIdx = null;

function renderSingle() {
  const rec = RECORDS[currentIdx];
  if (!rec) return;
  const { unit, flip, axes, showMarkers } = getSettings();
  const ul = unitLabels(unit);
  const d = convertRecord(rec, unit, flip);

  const stAmag = calcStats(d.amag);
  const stGmag = calcStats(d.gmag);
  const stAx = calcStats(d.ax), stAy = calcStats(d.ay), stAz = calcStats(d.az);
  const stGx = calcStats(d.gx), stGy = calcStats(d.gy), stGz = calcStats(d.gz);

  $('singleKpis').innerHTML = `
    <div class="kpi"><div class="kpi-lbl">File đang xem</div><div class="kpi-val" style="font-size:14px">${rec.name}</div><div class="hint">${rec.subtype} · ${rec.subject} · ${rec.fs_hz}Hz (${rec.n} mẫu)</div></div>
    <div class="kpi"><div class="kpi-lbl">Đỉnh va chạm Max |a|</div><div class="kpi-val" style="color:${rec.suspect_static ? '#f87171' : '#facc15'}">${stAmag.max.toFixed(2)} ${ul.acc}</div><div class="hint">Peak tại mẫu #${rec.peak_idx} (${(rec.peak_idx * 1000 / rec.fs_hz).toFixed(0)}ms)</div></div>
    <div class="kpi"><div class="kpi-lbl">Đáy rơi tự do Min |a|</div><div class="kpi-val" style="color:#38bdf8">${stAmag.min.toFixed(2)} ${ul.acc}</div><div class="hint">Biên độ Δ|a| = ${stAmag.p2p.toFixed(2)} ${ul.acc}</div></div>
    <div class="kpi"><div class="kpi-lbl">Đỉnh xoay Max |ω|</div><div class="kpi-val" style="color:#fb923c">${stGmag.max.toFixed(1)} ${ul.gyr}</div><div class="hint">Trigger tại mẫu #${rec.trig_idx}</div></div>
  `;

  $('accTitle').textContent = `Gia tốc kế (Accelerometer) — Đơn vị: ${ul.acc}`;
  $('gyrTitle').textContent = `Con quay hồi chuyển (Gyroscope) — Đơn vị: ${ul.gyr}`;

  const accSeries = [];
  if (axes.has('x'))   accSeries.push({ name: 'ax', data: d.ax, color: COLORS.x });
  if (axes.has('y'))   accSeries.push({ name: 'ay', data: d.ay, color: COLORS.y });
  if (axes.has('z'))   accSeries.push({ name: 'az', data: d.az, color: COLORS.z });
  if (axes.has('mag')) accSeries.push({ name: '|a|', data: d.amag, color: COLORS.mag, width: 2.2 });

  const gyrSeries = [];
  if (axes.has('x'))   gyrSeries.push({ name: 'gx', data: d.gx, color: COLORS.x });
  if (axes.has('y'))   gyrSeries.push({ name: 'gy', data: d.gy, color: COLORS.y });
  if (axes.has('z'))   gyrSeries.push({ name: 'gz', data: d.gz, color: COLORS.z });
  if (axes.has('mag')) gyrSeries.push({ name: '|ω|', data: d.gmag, color: COLORS.mag, width: 2.2 });

  const markers = showMarkers ? [
    { idx: rec.trig_idx, color: '#fbbf24', label: `Trigger #${rec.trig_idx}`, yOffset: 14 },
    { idx: rec.peak_idx, color: '#f87171', label: `Peak #${rec.peak_idx}`, yOffset: 28 }
  ] : [];

  const refLines = unit === 'gdps'
    ? [{ val: 1.0, color: '#64748b', label: '1g' }, { val: 2.5, color: '#f87171', label: 'Ngưỡng 2.5g' }]
    : (unit === 'si' ? [{ val: 9.81, color: '#64748b', label: '1g (9.81)' }, { val: 24.5, color: '#f87171', label: '2.5g' }] : []);

  const metaAcc = drawLineChart($('accCanvas'), d.t_ms, accSeries, { markers, refLines, hoverIdx: hoverSampleIdx });
  const metaGyr = drawLineChart($('gyrCanvas'), d.t_ms, gyrSeries, { markers, hoverIdx: hoverSampleIdx });
  lastSingleDraw = { d, ul, metaAcc, metaGyr };

  const rows = [
    ['ax', ul.acc, stAx, COLORS.x],
    ['ay', ul.acc, stAy, COLORS.y],
    ['az', ul.acc, stAz, COLORS.z],
    ['|a| (Tổng gia tốc)', ul.acc, stAmag, COLORS.mag],
    ['gx', ul.gyr, stGx, COLORS.x],
    ['gy', ul.gyr, stGy, COLORS.y],
    ['gz', ul.gyr, stGz, COLORS.z],
    ['|ω| (Tổng vận tốc góc)', ul.gyr, stGmag, COLORS.mag],
  ];
  const fmt = (v, u) => u === 'LSB' ? v.toFixed(0) : (u === '°/s' ? v.toFixed(1) : v.toFixed(3));
  $('statsTable').querySelector('tbody').innerHTML = rows.map(([nm, u, s, c]) => `
    <tr>
      <td><span class="dot" style="background:${c};margin-right:6px"></span><b>${nm}</b></td>
      <td>${u}</td>
      <td>${fmt(s.min, u)}</td>
      <td>${fmt(s.max, u)}</td>
      <td style="color:#f8fafc;font-weight:700">${fmt(s.p2p, u)}</td>
      <td>${fmt(s.mean, u)}</td>
      <td>${fmt(s.std, u)}</td>
    </tr>
  `).join('');
}

function attachHover(canvasId, tipId) {
  const cv = $(canvasId);
  const tip = $(tipId);
  cv.addEventListener('mousemove', e => {
    const chartMeta = lastSingleDraw && (canvasId === 'accCanvas' ? lastSingleDraw.metaAcc : lastSingleDraw.metaGyr);
    if (!chartMeta) return;
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const { pad, pw, tMin, tMax } = chartMeta;
    if (mx < pad.l || mx > rect.width - pad.r) {
      hoverSampleIdx = null; tip.style.display = 'none'; renderSingle(); return;
    }
    const tTarget = tMin + ((mx - pad.l) / pw) * (tMax - tMin);
    const tArr = lastSingleDraw.d.t_ms;
    let idx = Math.round(((tTarget - tMin) / (tMax - tMin)) * (tArr.length - 1));
    idx = Math.max(0, Math.min(tArr.length - 1, idx));
    hoverSampleIdx = idx;
    renderSingle();

    const { d, ul } = lastSingleDraw;
    const isAcc = canvasId === 'accCanvas';
    tip.innerHTML = isAcc
      ? `<b>Mẫu #${idx} (${(d.t_ms[idx]/1000).toFixed(2)}s)</b><br>
         <span style="color:${COLORS.x}">ax: ${d.ax[idx].toFixed(3)} ${ul.acc}</span><br>
         <span style="color:${COLORS.y}">ay: ${d.ay[idx].toFixed(3)} ${ul.acc}</span><br>
         <span style="color:${COLORS.z}">az: ${d.az[idx].toFixed(3)} ${ul.acc}</span><br>
         <span style="color:${COLORS.mag}"><b>|a|: ${d.amag[idx].toFixed(3)} ${ul.acc}</b></span>`
      : `<b>Mẫu #${idx} (${(d.t_ms[idx]/1000).toFixed(2)}s)</b><br>
         <span style="color:${COLORS.x}">gx: ${d.gx[idx].toFixed(2)} ${ul.gyr}</span><br>
         <span style="color:${COLORS.y}">gy: ${d.gy[idx].toFixed(2)} ${ul.gyr}</span><br>
         <span style="color:${COLORS.z}">gz: ${d.gz[idx].toFixed(2)} ${ul.gyr}</span><br>
         <span style="color:${COLORS.mag}"><b>|ω|: ${d.gmag[idx].toFixed(2)} ${ul.gyr}</b></span>`;
    tip.style.display = 'block';
    const tx = (mx > rect.width * 0.65) ? (mx - tip.offsetWidth - 14) : (mx + 14);
    tip.style.left = Math.max(8, tx) + 'px';
    tip.style.top = '12px';
  });
  cv.addEventListener('mouseleave', () => {
    hoverSampleIdx = null;
    tip.style.display = 'none';
    renderSingle();
  });
}

function renderOverlay() {
  const { unit, flip } = getSettings();
  const ul = unitLabels(unit);
  const ch = $('ovChannel').value;
  const align = $('ovAlign').value;
  const hideStatic = $('ovHideStatic').checked;
  const showIndiv = $('ovShowIndiv').checked;

  const { ctx, w, h } = setupCanvas($('ovCanvas'));
  const pad = { l: 58, r: 20, t: 22, b: 32 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, w, h);

  const selected = filteredIndices
    .map(i => RECORDS[i])
    .filter(r => !hideStatic || !r.suspect_static);

  if (!selected.length) {
    ctx.fillStyle = '#94a3b8'; ctx.font = '14px system-ui';
    ctx.fillText('Không có dữ liệu phù hợp bộ lọc hiện tại.', pad.l + 10, pad.t + 30);
    return;
  }

  // Chuẩn bị dữ liệu căn chỉnh theo t (ms)
  const groups = {};
  let tMin = Infinity, tMax = -Infinity, ymin = Infinity, ymax = -Infinity;

  for (const r of selected) {
    const d = convertRecord(r, unit, flip);
    const vals = d[ch];
    let shiftMs = 0;
    if (align === 'peak' && r.peak_idx >= 0 && r.peak_idx < r.t_ms.length) shiftMs = r.t_ms[r.peak_idx];
    else if (align === 'trig' && r.trig_idx >= 0 && r.trig_idx < r.t_ms.length) shiftMs = r.t_ms[r.trig_idx];

    const ts = r.t_ms.map(t => t - shiftMs);
    for (let i = 0; i < ts.length; i++) {
      if (ts[i] < tMin) tMin = ts[i];
      if (ts[i] > tMax) tMax = ts[i];
      if (vals[i] < ymin) ymin = vals[i];
      if (vals[i] > ymax) ymax = vals[i];
    }
    (groups[r.subtype] = groups[r.subtype] || []).push({ ts, vals, dt: 1000 / r.fs_hz });
  }

  if (align !== 'raw') { tMin = -1200; tMax = 1500; }
  const yPad = (ymax - ymin) * 0.08 || 1;
  ymin -= yPad; ymax += yPad;
  const xOf = t => pad.l + ((t - tMin) / (tMax - tMin)) * pw;
  const yOf = v => pad.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

  // Grid
  ctx.strokeStyle = '#1e293b'; ctx.fillStyle = '#94a3b8'; ctx.font = '11px system-ui';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 6; i++) {
    const v = ymin + (ymax - ymin) * (i / 6);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2), pad.l - 6, y + 4);
  }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 6; i++) {
    const t = tMin + (tMax - tMin) * (i / 6);
    const x = xOf(t);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    ctx.fillText((t / 1000).toFixed(2) + 's', x, h - 10);
  }
  if (align !== 'raw') {
    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = '#f87171';
    ctx.beginPath(); ctx.moveTo(xOf(0), pad.t); ctx.lineTo(xOf(0), h - pad.b); ctx.stroke();
    ctx.restore();
  }

  const legendParts = [];
  for (const [sub, list] of Object.entries(groups)) {
    const col = COLORS[sub] || COLORS.other;
    legendParts.push(`<span class="dot" style="background:${col};margin-right:4px"></span><b>${sub}</b> (${list.length} mẫu — đường đậm là Trung bình, vùng mờ là ±1 Std)`);

    // Vẽ từng file mờ
    if (showIndiv) {
      ctx.strokeStyle = col + '40';
      ctx.lineWidth = 1;
      for (const item of list) {
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < item.ts.length; i++) {
          if (item.ts[i] < tMin || item.ts[i] > tMax) continue;
          const x = xOf(item.ts[i]), y = yOf(item.vals[i]);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }

    // Tính đường Mean ± Std theo bước 10ms
    const bins = [];
    for (let t = Math.ceil(tMin / 10) * 10; t <= tMax; t += 10) {
      const bucket = [];
      for (const item of list) {
        const idx = Math.round((t - item.ts[0]) / item.dt);
        if (idx >= 0 && idx < item.vals.length) bucket.push(item.vals[idx]);
      }
      if (bucket.length >= Math.max(1, Math.floor(list.length * 0.4))) {
        const mean = bucket.reduce((a, b) => a + b, 0) / bucket.length;
        const std = Math.sqrt(bucket.reduce((a, b) => a + (b - mean) ** 2, 0) / bucket.length);
        bins.push({ t, mean, std });
      }
    }

    if (bins.length > 1) {
      // Vùng ±1 Std
      ctx.fillStyle = col + '28';
      ctx.beginPath();
      bins.forEach((b, i) => { const x = xOf(b.t), y = yOf(b.mean + b.std); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      for (let i = bins.length - 1; i >= 0; i--) ctx.lineTo(xOf(bins[i].t), yOf(bins[i].mean - bins[i].std));
      ctx.closePath();
      ctx.fill();

      // Đường Mean đậm
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      bins.forEach((b, i) => { const x = xOf(b.t), y = yOf(b.mean); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
    }
  }
  const uName = ch.startsWith('a') ? ul.acc : ul.gyr;
  $('ovLegend').innerHTML = `Đơn vị: <b>${uName}</b> · ` + legendParts.join(' &nbsp;|&nbsp; ');
}

function renderOverview() {
  const { unit, flip } = getSettings();
  const ul = unitLabels(unit);
  const metric = $('barMetric').value;
  const { ctx, w, h } = setupCanvas($('barCanvas'));
  const pad = { l: 58, r: 16, t: 20, b: 64 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, w, h);

  const items = filteredIndices.map(idx => {
    const rec = RECORDS[idx];
    const d = convertRecord(rec, unit, flip);
    const sA = calcStats(d.amag), sG = calcStats(d.gmag);
    const sAx = calcStats(d.ax), sAy = calcStats(d.ay), sAz = calcStats(d.az);
    let val = sA.max;
    if (metric === 'min_a') val = sA.min;
    else if (metric === 'p2p_a') val = sA.p2p;
    else if (metric === 'max_g') val = sG.max;
    else if (metric === 'p2p_ax') val = sAx.p2p;
    else if (metric === 'p2p_ay') val = sAy.p2p;
    else if (metric === 'p2p_az') val = sAz.p2p;
    return { idx, rec, val, sA, sG, sAx, sAy, sAz };
  });

  const ymax = Math.max(1, ...items.map(it => it.val)) * 1.12;
  const yOf = v => pad.t + ph - (v / ymax) * ph;

  ctx.strokeStyle = '#1e293b'; ctx.fillStyle = '#94a3b8'; ctx.font = '11px system-ui'; ctx.textAlign = 'right';
  for (let i = 0; i <= 5; i++) {
    const v = ymax * (i / 5);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(v >= 100 ? v.toFixed(0) : v.toFixed(2), pad.l - 6, y + 4);
  }

  barRects = [];
  const gap = 3;
  const bw = Math.max(6, (pw / Math.max(1, items.length)) - gap);
  items.forEach((it, k) => {
    const x = pad.l + k * (bw + gap) + gap / 2;
    const y = yOf(it.val);
    const bh = pad.t + ph - y;
    const col = it.rec.suspect_static ? '#ef4444' : (COLORS[it.rec.subtype] || COLORS.other);
    ctx.fillStyle = col;
    ctx.fillRect(x, y, bw, bh);
    barRects.push({ x, y, w: bw, h: bh, it });

    // Nhãn ngắn dưới cột
    const shortId = it.rec.name.replace(/^.*_(\d+)\.csv$/, '$1');
    ctx.save();
    ctx.translate(x + bw / 2, pad.t + ph + 8);
    ctx.rotate(-Math.PI / 3);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px system-ui';
    ctx.textAlign = 'right';
    ctx.fillText(shortId, 0, 0);
    ctx.restore();
  });

  const fmtA = v => unit === 'raw' ? v.toFixed(0) : v.toFixed(2);
  const fmtG = v => unit === 'raw' ? v.toFixed(0) : v.toFixed(1);
  $('overviewTableTitle').textContent = `Bảng tổng hợp biên độ dao động (${items.length} file)`;
  $('overviewTable').querySelector('tbody').innerHTML = items.map(it => `
    <tr style="cursor:pointer" onclick="jumpToFile(${it.idx})">
      <td><b>${it.rec.name}</b></td>
      <td>${it.rec.subtype}</td>
      <td>${fmtA(it.sA.min)} ${ul.acc}</td>
      <td style="color:#facc15;font-weight:700">${fmtA(it.sA.max)} ${ul.acc}</td>
      <td>${fmtA(it.sAx.p2p)}</td>
      <td>${fmtA(it.sAy.p2p)}</td>
      <td>${fmtA(it.sAz.p2p)}</td>
      <td>${fmtG(it.sG.max)} ${ul.gyr}</td>
      <td>${it.rec.suspect_static ? '<span class="badge b-warn">⚠ Tĩnh</span>' : '<span style="color:#34d399">OK</span>'}</td>
    </tr>
  `).join('');
}

function jumpToFile(idx) {
  currentIdx = idx;
  switchTab('single');
  renderFileList();
  renderCurrentTab();
}

function renderFileList() {
  const sub = $('subtypeFilter').value;
  const q = $('searchBox').value.trim().toLowerCase();
  filteredIndices = RECORDS.map((r, i) => ({ r, i }))
    .filter(({ r }) => (sub === 'ALL' || r.subtype === sub) && (!q || r.name.toLowerCase().includes(q)))
    .map(({ i }) => i);

  if (!filteredIndices.includes(currentIdx) && filteredIndices.length) {
    currentIdx = filteredIndices[0];
  }
  $('fileCountInfo').textContent = `Hiển thị ${filteredIndices.length} / ${RECORDS.length} file`;

  $('fileList').innerHTML = filteredIndices.map(i => {
    const r = RECORDS[i];
    const bCls = r.subtype === 'forward' ? 'b-fwd' : (r.subtype === 'backward' ? 'b-bwd' : 'b-oth');
    return `
      <div class="file-item ${i === currentIdx ? 'active' : ''}" onclick="selectFile(${i})">
        <div class="file-name">
          <span>${r.name}</span>
          ${r.suspect_static ? '<span class="badge b-warn">⚠ Tĩnh</span>' : `<span class="badge ${bCls}">${r.subtype}</span>`}
        </div>
        <div class="file-meta">
          <span>|a|: ${r.min_a_g}..<b>${r.max_a_g}g</b></span>
          <span>|ω|max: ${r.max_g_dps}°/s</span>
        </div>
      </div>`;
  }).join('');
}

function selectFile(idx) {
  currentIdx = idx;
  renderFileList();
  renderCurrentTab();
}

function switchTab(t) {
  activeTab = t;
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === t));
  $('tab-single').classList.toggle('hidden', t !== 'single');
  $('tab-overlay').classList.toggle('hidden', t !== 'overlay');
  $('tab-overview').classList.toggle('hidden', t !== 'overview');
  renderCurrentTab();
}

function renderCurrentTab() {
  if (activeTab === 'single') renderSingle();
  else if (activeTab === 'overlay') renderOverlay();
  else renderOverview();
}

function exportCanvas(canvasId, prefix) {
  const cv = $(canvasId);
  const a = document.createElement('a');
  const name = RECORDS[currentIdx] ? RECORDS[currentIdx].name.replace('.csv', '') : 'chart';
  a.download = `${prefix}_${name}.png`;
  a.href = cv.toDataURL('image/png');
  a.click();
}

// Init controls
(function init() {
  const subtypes = ['ALL', ...new Set(RECORDS.map(r => r.subtype))];
  $('subtypeFilter').innerHTML = subtypes.map(s => `<option value="${s}">${s === 'ALL' ? 'Tất cả loại (' + RECORDS.length + ')' : 'Loại: ' + s}</option>`).join('');

  document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
  ['unitSel', 'flipChk', 'markerChk', 'ovChannel', 'ovAlign', 'ovHideStatic', 'ovShowIndiv', 'barMetric']
    .forEach(id => $(id).addEventListener('change', renderCurrentTab));
  document.querySelectorAll('.axChk').forEach(el => el.addEventListener('change', renderCurrentTab));
  $('subtypeFilter').addEventListener('change', () => { renderFileList(); renderCurrentTab(); });
  $('searchBox').addEventListener('input', () => { renderFileList(); renderCurrentTab(); });

  attachHover('accCanvas', 'accTip');
  attachHover('gyrCanvas', 'gyrTip');

  // Click / Hover trên biểu đồ cột Overview
  const bcv = $('barCanvas'), btip = $('barTip');
  bcv.addEventListener('mousemove', e => {
    const rect = bcv.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const hit = barRects.find(b => mx >= b.x && mx <= b.x + b.w);
    if (!hit) { btip.style.display = 'none'; bcv.style.cursor = 'default'; return; }
    bcv.style.cursor = 'pointer';
    btip.innerHTML = `<b>${hit.it.rec.name}</b> (${hit.it.rec.subtype})<br>Giá trị: <b>${hit.it.val.toFixed(2)}</b><br><i>Click để xem chi tiết</i>`;
    btip.style.display = 'block';
    btip.style.left = Math.min(mx + 12, rect.width - 190) + 'px';
    btip.style.top = '14px';
  });
  bcv.addEventListener('mouseleave', () => { btip.style.display = 'none'; });
  bcv.addEventListener('click', e => {
    const rect = bcv.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const hit = barRects.find(b => mx >= b.x && mx <= b.x + b.w);
    if (hit) jumpToFile(hit.it.idx);
  });

  // Phím mũi tên lên/xuống để duyệt nhanh file
  window.addEventListener('keydown', e => {
    if (document.activeElement.tagName === 'INPUT' || document.activeElement.tagName === 'SELECT') return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const pos = filteredIndices.indexOf(currentIdx);
      if (pos < 0) return;
      const next = e.key === 'ArrowDown' ? Math.min(filteredIndices.length - 1, pos + 1) : Math.max(0, pos - 1);
      selectFile(filteredIndices[next]);
    }
  });
  window.addEventListener('resize', renderCurrentTab);

  renderFileList();
  renderCurrentTab();
})();
</script>
</body>
</html>
"""


def main():
    ml_dir = Path(__file__).resolve().parent.parent
    default_dir = ml_dir / "datasets" / "raw_100hz"
    parser = argparse.ArgumentParser(description="Trực quan hóa dữ liệu dao động IMU té ngã")
    parser.add_argument("--dir", type=Path, default=default_dir, help="Thư mục chứa các file CSV dataset")
    parser.add_argument("--out", type=Path, default=ml_dir / "fall_dataset_report.html",
                        help="Đường dẫn file HTML dashboard xuất ra")
    parser.add_argument("--no-open", action="store_true", help="Không tự động mở trình duyệt")
    args = parser.parse_args()

    csv_files = sorted(Path(p) for p in glob.glob(str(args.dir / "**" / "*.csv"), recursive=True))
    if not csv_files:
        print(f"Không tìm thấy file CSV nào trong: {args.dir}")
        sys.exit(1)

    records = [parse_csv_file(f, args.dir) for f in csv_files]
    print_terminal_summary(records)

    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(records, separators=(",", ":")))
    args.out.write_text(html, encoding="utf-8")
    print(f"\n✔ Đã tạo Dashboard tương tác tại: {args.out}")

    if not args.no_open:
        webbrowser.open(args.out.as_uri())


if __name__ == "__main__":
    main()
