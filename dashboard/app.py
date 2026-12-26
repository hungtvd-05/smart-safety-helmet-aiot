#!/usr/bin/env python3
"""
Streamlit Real-Time Smart Helmet Fall & SOS Map Dashboard
- Nhận dữ liệu từ ESP8266 Receiver qua cổng USB Serial (dòng "JSON:{...}")
  (tự hỗ trợ pyserial HOẶC đọc trực tiếp /dev/ttyUSB* bằng termios Linux — không cần cài thêm thư viện!)
- Tích hợp sẵn HTTP REST API (POST http://localhost:5050/api/telemetry)
- Bản đồ Leaflet.js (OpenStreetMap / Vệ tinh) với hiệu ứng vòng radar NHẤP NHÁY ĐỎ khi Té ngã / SOS
- Tích hợp chế độ Giả lập (Demo) ngay trên Sidebar để test tức thì

Cách chạy:
    streamlit run dashboard/app.py
"""

import glob
import json
import os
import select
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import streamlit as st
import streamlit.components.v1 as components

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False

try:
    import termios
    HAS_TERMIOS = True
except ImportError:
    HAS_TERMIOS = False

API_PORT = 5050

STATUS_META = {
    0: {"code": "NORMAL",      "label": "Bình thường",        "badge": "🟢 Bình thường",     "alert": False},
    1: {"code": "FALL",        "label": "PHÁT HIỆN TÉ NGÃ!",  "badge": "🚨 TÉ NGÃ (FALL)",   "alert": True},
    2: {"code": "SOS",         "label": "KHẨN CẤP (SOS)!",    "badge": "🆘 KHẨN CẤP (SOS)",  "alert": True},
    3: {"code": "FALSE_ALARM", "label": "Đã hủy báo giả",     "badge": "✅ An toàn (Đã hủy)", "alert": False},
}


# ==================== BỘ QUẢN LÝ TRẠNG THÁI CHUNG (THREAD-SAFE) ====================
class TelemetryHub:
    def __init__(self):
        self.lock = threading.Lock()
        self.helmets = {}          # key = mac (nếu có) hoặc f"NODE_{node_id}"
        self.events = deque(maxlen=60)
        self.serial_status = "Chưa kết nối Serial"
        self.serial_connected = False
        self.serial_port = ""
        self._stop_serial = threading.Event()
        self._serial_thread = None
        self.api_started = False
        self.api_error = ""
        self.total_packets = 0

    def ingest_packet(self, data: dict, source: str = "serial"):
        now_ts = time.time()
        now_str = datetime.now().strftime("%H:%M:%S")

        node_id = int(data.get("node_id", 0))
        mac = str(data.get("mac", "")).strip().upper()
        key = mac if mac else f"NODE_{node_id}"

        status = int(data.get("status", 0))
        st_info = STATUS_META.get(status, STATUS_META[0])

        lat = float(data.get("lat", data.get("latitude", 0.0)))
        lon = float(data.get("lon", data.get("longitude", 0.0)))
        gps_valid = int(data.get("gps_valid", 1 if (abs(lat) > 0.0001 or abs(lon) > 0.0001) else 0))

        with self.lock:
            prev = self.helmets.get(key, {})
            # Nếu gói mới chưa có GPS fix, giữ lại tọa độ GPS gần nhất đã từng có
            if not gps_valid and prev.get("has_last_gps"):
                lat = prev["lat"]
                lon = prev["lon"]
                has_last_gps = True
            else:
                has_last_gps = bool(gps_valid)

            rec = {
                "key": key,
                "node_id": node_id,
                "mac": mac or f"NODE-{node_id}",
                "status": status,
                "status_code": st_info["code"],
                "status_label": st_info["label"],
                "status_badge": st_info["badge"],
                "is_alert": st_info["alert"],
                "battery_pct": int(data.get("battery_pct", 0)),
                "battery_v": float(data.get("battery_v", 0.0)),
                "gps_valid": gps_valid,
                "has_last_gps": has_last_gps,
                "satellites": int(data.get("satellites", 0)),
                "lat": lat,
                "lon": lon,
                "fall_prob": float(data.get("fall_prob", 0.0)),
                "temp": float(data.get("temp", data.get("temperature", -999.0))),
                "hum": float(data.get("hum", data.get("humidity", -1.0))),
                "counter": int(data.get("counter", 0)),
                "source": source,
                "last_seen_ts": now_ts,
                "last_seen_str": now_str,
            }
            prev_status = prev.get("status", -1)
            self.helmets[key] = rec
            self.total_packets += 1

            # Ghi lịch sử sự kiện khi đổi trạng thái hoặc có cảnh báo
            if status != prev_status or status in (1, 2, 3):
                self.events.appendleft(
                    {
                        "time": now_str,
                        "node": f"Mũ #{node_id}",
                        "mac": rec["mac"],
                        "event": st_info["badge"],
                        "detail": (
                            f"P(Fall)={rec['fall_prob']*100:.1f}% | Pin {rec['battery_pct']}% | "
                            f"{rec['temp']:.1f}°C" if rec["temp"] > -100 else f"Pin {rec['battery_pct']}%"
                        ),
                        "gps": f"{lat:.6f}, {lon:.6f}" if has_last_gps else "Chưa có GPS",
                        "is_alert": st_info["alert"],
                    }
                )

    def acknowledge_alert(self, key: str):
        with self.lock:
            if key in self.helmets:
                self.helmets[key]["status"] = 0
                self.helmets[key]["status_code"] = "NORMAL"
                self.helmets[key]["status_label"] = "Đã xác nhận xử lý"
                self.helmets[key]["status_badge"] = "🟢 Đã xác nhận"
                self.helmets[key]["is_alert"] = False
                self.events.appendleft(
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "node": f"Mũ #{self.helmets[key]['node_id']}",
                        "mac": self.helmets[key]["mac"],
                        "event": "✅ Xác nhận trên Web",
                        "detail": "Người trực đã xác nhận xử lý cảnh báo",
                        "gps": "-",
                        "is_alert": False,
                    }
                )

    def remove_helmet(self, key: str):
        with self.lock:
            self.helmets.pop(key, None)

    def prune_offline(self, timeout_s: float):
        now = time.time()
        with self.lock:
            to_del = [k for k, v in self.helmets.items() if (now - v["last_seen_ts"]) > timeout_s]
            for k in to_del:
                self.helmets.pop(k, None)

    def clear_all(self):
        with self.lock:
            self.helmets.clear()
            self.events.clear()

    def snapshot(self):
        with self.lock:
            return (
                dict(self.helmets),
                list(self.events),
                self.serial_connected,
                self.serial_status,
                self.total_packets,
            )

    # ---------- SERIAL READER (pyserial hoặc Linux termios fallback) ----------
    def start_serial(self, port: str, baud: int = 115200):
        self.stop_serial()
        self._stop_serial.clear()
        self.serial_port = port
        self._serial_thread = threading.Thread(
            target=self._serial_loop, args=(port, baud), daemon=True
        )
        self._serial_thread.start()

    def stop_serial(self):
        self._stop_serial.set()
        if self._serial_thread and self._serial_thread.is_alive():
            self._serial_thread.join(timeout=1.5)
        with self.lock:
            self.serial_connected = False
            self.serial_status = "Đã ngắt kết nối Serial"

    def _handle_serial_line(self, line: str):
        line = line.strip()
        if not line:
            return
        if line.startswith("JSON:"):
            payload = line[5:].strip()
        elif line.startswith("{") and line.endswith("}"):
            payload = line
        else:
            return
        try:
            obj = json.loads(payload)
            if isinstance(obj, dict) and ("node_id" in obj or "status" in obj):
                self.ingest_packet(obj, source="serial")
        except json.JSONDecodeError:
            pass

    def _serial_loop(self, port: str, baud: int):
        if HAS_PYSERIAL:
            try:
                ser = serial.Serial(port, baud, timeout=0.5)
                with self.lock:
                    self.serial_connected = True
                    self.serial_status = f"Đang kết nối {port} @ {baud} (pyserial)"
                while not self._stop_serial.is_set():
                    raw = ser.readline()
                    if raw:
                        self._handle_serial_line(raw.decode("utf-8", errors="ignore"))
                ser.close()
            except Exception as e:
                with self.lock:
                    self.serial_connected = False
                    self.serial_status = f"Lỗi Serial ({port}): {e}"
            return

        # Fallback không cần pyserial trên Linux (dùng termios)
        if HAS_TERMIOS:
            fd = None
            try:
                fd = os.open(port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
                attrs = termios.tcgetattr(fd)
                baud_const = getattr(termios, f"B{baud}", termios.B115200)
                attrs[0] = 0
                attrs[1] = 0
                attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
                attrs[3] = 0
                attrs[4] = baud_const
                attrs[5] = baud_const
                termios.tcsetattr(fd, termios.TCSANOW, attrs)

                with self.lock:
                    self.serial_connected = True
                    self.serial_status = f"Đang kết nối {port} @ {baud} (Linux termios)"

                buf = b""
                while not self._stop_serial.is_set():
                    rlist, _, _ = select.select([fd], [], [], 0.3)
                    if rlist:
                        chunk = os.read(fd, 512)
                        if chunk:
                            buf += chunk
                            while b"\n" in buf:
                                line_b, buf = buf.split(b"\n", 1)
                                self._handle_serial_line(line_b.decode("utf-8", errors="ignore"))
            except Exception as e:
                with self.lock:
                    self.serial_connected = False
                    self.serial_status = f"Lỗi mở cổng {port}: {e}"
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            return

        with self.lock:
            self.serial_connected = False
            self.serial_status = "Cần cài pyserial (pip install pyserial)"

    # ---------- HTTP REST API SERVER (CỔNG 5050) ----------
    def start_http_api(self, port: int = API_PORT):
        if self.api_started:
            return
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass  # Tắt log spam trên terminal

            def _send_json(self, code: int, obj: dict):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/helmets":
                    helmets, _, _, _, total = hub.snapshot()
                    self._send_json(200, {"ok": True, "total_packets": total, "helmets": list(helmets.values())})
                else:
                    self._send_json(200, {"ok": True, "endpoints": ["POST /api/telemetry", "GET /api/helmets"]})

            def do_POST(self):
                if self.path != "/api/telemetry":
                    self._send_json(404, {"ok": False, "err": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8", errors="replace")
                    obj = json.loads(raw)
                    hub.ingest_packet(obj, source="http_api")
                    self._send_json(200, {"ok": True})
                except Exception as e:
                    self._send_json(400, {"ok": False, "err": str(e)})

        try:
            server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            self.api_started = True
        except OSError as e:
            self.api_error = f"Cổng API {port} đang bận: {e}"


@st.cache_resource
def get_hub() -> TelemetryHub:
    hub = TelemetryHub()
    hub.start_http_api(API_PORT)
    return hub


def list_serial_ports() -> list[str]:
    if HAS_PYSERIAL:
        return [p.device for p in serial.tools.list_ports.comports()]
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return ports


# ==================== BẢN ĐỒ LEAFLET.JS VỚI HIỆU ỨNG NHẤP NHÁY ĐỎ ====================
def build_leaflet_html(
    helmets: list[dict],
    default_lat: float,
    default_lon: float,
    use_fallback_gps: bool,
    auto_focus_alert: bool,
    enable_sound: bool,
    map_style: str,
) -> str:
    markers = []
    for idx, h in enumerate(helmets):
        has_gps = h["has_last_gps"] and (abs(h["lat"]) > 0.0001 or abs(h["lon"]) > 0.0001)
        if has_gps:
            lat, lon = h["lat"], h["lon"]
            gps_note = f"{lat:.6f}, {lon:.6f} ({h['satellites']} vệ tinh)"
        elif use_fallback_gps:
            # Tách nhẹ các mũ quanh điểm mặc định để không đè nhau khi test trong nhà
            lat = default_lat + (idx * 0.00018)
            lon = default_lon + (idx * 0.00022)
            gps_note = "Tọa độ mặc định (chưa có GPS fix)"
        else:
            continue

        markers.append(
            {
                "node_id": h["node_id"],
                "mac": h["mac"],
                "status": h["status"],
                "status_code": h["status_code"],
                "status_badge": h["status_badge"],
                "is_alert": h["is_alert"],
                "lat": lat,
                "lon": lon,
                "gps_note": gps_note,
                "temp": h["temp"],
                "hum": h["hum"],
                "battery_pct": h["battery_pct"],
                "battery_v": h["battery_v"],
                "fall_prob": h["fall_prob"],
                "last_seen": h["last_seen_str"],
            }
        )

    any_alert = any(m["is_alert"] for m in markers)
    data_json = json.dumps(markers, ensure_ascii=False)

    tile_url = (
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        if map_style == "Vệ tinh (Satellite)"
        else "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
    )
    tile_attr = "Esri World Imagery" if map_style == "Vệ tinh (Satellite)" else "&copy; OpenStreetMap"

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ margin:0; padding:0; width:100%; height:100%; background:#0f172a; font-family:system-ui,sans-serif; }}

  /* Marker bình thường (xanh lá) */
  .mk-wrap {{ position: relative; width: 22px; height: 22px; }}
  .mk-core-ok {{
    width: 18px; height: 18px; border-radius: 50%;
    background: #16a34a; border: 3px solid #ffffff;
    box-shadow: 0 0 10px rgba(22,163,74,0.8);
    position: absolute; top: 2px; left: 2px;
  }}

  /* Marker CẢNH BÁO TÉ NGÃ / SOS — NHẤP NHÁY ĐỎ RỰC + VÒNG RADAR LAN TỎA */
  .mk-core-alert {{
    width: 20px; height: 20px; border-radius: 50%;
    background: #ef4444; border: 3px solid #fff;
    box-shadow: 0 0 16px #dc2626, 0 0 28px #ef4444;
    position: absolute; top: 1px; left: 1px;
    animation: blink-core 0.65s infinite alternate;
  }}
  .mk-pulse-1, .mk-pulse-2 {{
    position: absolute; top: 50%; left: 50%;
    width: 24px; height: 24px; margin: -12px 0 0 -12px;
    border-radius: 50%;
    background: rgba(239, 68, 68, 0.55);
    border: 2px solid #ef4444;
    animation: pulse-ring 1.3s cubic-bezier(0.215, 0.61, 0.355, 1) infinite;
    pointer-events: none;
  }}
  .mk-pulse-2 {{ animation-delay: 0.65s; }}

  .mk-sos .mk-core-alert {{ animation-duration: 0.35s; background: #dc2626; }}
  .mk-sos .mk-pulse-1, .mk-sos .mk-pulse-2 {{ animation-duration: 0.9s; }}

  @keyframes pulse-ring {{
    0%   {{ transform: scale(0.9); opacity: 0.95; }}
    80%  {{ transform: scale(4.2); opacity: 0.08; }}
    100% {{ transform: scale(4.6); opacity: 0; }}
  }}
  @keyframes blink-core {{
    0%   {{ background: #ef4444; transform: scale(1.0); }}
    100% {{ background: #fef08a; transform: scale(1.18); }}
  }}

  .helmet-lbl {{
    background: rgba(15, 23, 42, 0.9); color: #f8fafc; border: 1px solid #475569;
    border-radius: 6px; padding: 2px 7px; font-weight: 700; font-size: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4);
  }}
  .helmet-lbl-alert {{
    background: #dc2626 !important; color: #fff !important; border: 2px solid #fef08a !important;
    animation: lbl-blink 0.7s infinite alternate;
  }}
  @keyframes lbl-blink {{
    from {{ box-shadow: 0 0 6px #ef4444; }}
    to   {{ box-shadow: 0 0 18px #fef08a; }}
  }}
</style>
</head>
<body>
<div id="map"></div>
<script>
  const MARKERS = {data_json};
  const DEFAULT_LAT = {default_lat};
  const DEFAULT_LON = {default_lon};
  const AUTO_FOCUS = {"true" if auto_focus_alert else "false"};
  const ENABLE_SOUND = {"true" if (enable_sound and any_alert) else "false"};

  let center = [DEFAULT_LAT, DEFAULT_LON];
  let zoom = 16;

  const alerts = MARKERS.filter(m => m.is_alert);
  if (AUTO_FOCUS && alerts.length > 0) {{
    center = [alerts[0].lat, alerts[0].lon];
    zoom = 18;
  }} else if (MARKERS.length > 0) {{
    center = [MARKERS[0].lat, MARKERS[0].lon];
    zoom = 17;
  }}

  const map = L.map('map').setView(center, zoom);
  L.tileLayer('{tile_url}', {{ maxZoom: 20, attribution: '{tile_attr}' }}).addTo(map);

  const bounds = [];
  for (const m of MARKERS) {{
    bounds.push([m.lat, m.lon]);
    const isSos = m.status === 2;
    const htmlIcon = m.is_alert
      ? `<div class="mk-wrap ${{isSos ? 'mk-sos' : ''}}">
           <div class="mk-pulse-1"></div>
           <div class="mk-pulse-2"></div>
           <div class="mk-core-alert"></div>
         </div>`
      : `<div class="mk-wrap"><div class="mk-core-ok"></div></div>`;

    const icon = L.divIcon({{
      className: '',
      html: htmlIcon,
      iconSize: [22, 22],
      iconAnchor: [11, 11]
    }});

    const tempStr = m.temp > -100 ? `${{m.temp.toFixed(1)}}°C · ${{m.hum.toFixed(0)}}%` : 'Chưa có SHT40';
    const probStr = m.status === 1 ? `<br><b>Xác suất AI:</b> ${{(m.fall_prob*100).toFixed(1)}}%` : '';
    const popupHtml = `
      <div style="min-width:210px;line-height:1.5">
        <div style="font-size:15px;font-weight:700;color:${{m.is_alert ? '#dc2626' : '#15803d'}}">
          Mũ #${{m.node_id}} — ${{m.status_badge}}
        </div>
        <div style="font-size:11px;color:#64748b">MAC: ${{m.mac}} · Cập nhật: ${{m.last_seen}}</div>
        <hr style="margin:5px 0"/>
        <b>Pin:</b> ${{m.battery_pct}}% (${{m.battery_v.toFixed(2)}}V)<br>
        <b>Môi trường:</b> ${{tempStr}}${{probStr}}<br>
        <b>GPS:</b> ${{m.gps_note}}<br>
        <a href="https://maps.google.com/?q=${{m.lat}},${{m.lon}}" target="_blank">🗺 Mở Google Maps</a>
      </div>`;

    const marker = L.marker([m.lat, m.lon], {{ icon }}).addTo(map);
    marker.bindPopup(popupHtml);

    const lblText = m.is_alert
      ? `Mũ #${{m.node_id}} · ${{m.status === 2 ? '🆘 SOS' : '🚨 TÉ NGÃ'}}`
      : `Mũ #${{m.node_id}} · ${{m.battery_pct}}%`;
    marker.bindTooltip(lblText, {{
      permanent: true,
      direction: 'top',
      offset: [0, -14],
      className: m.is_alert ? 'helmet-lbl helmet-lbl-alert' : 'helmet-lbl'
    }});

    if (m.is_alert) marker.openPopup();
  }}

  if (!AUTO_FOCUS && bounds.length > 1) {{
    map.fitBounds(bounds, {{ padding: [50, 50], maxZoom: 18 }});
  }}

  // Phát 1 tiếng beep cảnh báo nhẹ trên trình duyệt nếu bật âm thanh
  if (ENABLE_SOUND) {{
    try {{
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = 880;
      gain.gain.value = 0.08;
      osc.connect(gain); gain.connect(ctx.destination);
      osc.start();
      setTimeout(() => {{ osc.stop(); ctx.close(); }}, 180);
    }} catch (e) {{}}
  }}
</script>
</body>
</html>"""


# ==================== GIAO DIỆN STREAMLIT ====================
st.set_page_config(
    page_title="Giám sát Mũ Bảo Hộ — Té Ngã & SOS",
    page_icon="⛑️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .alert-banner {
        background: linear-gradient(90deg, #b91c1c, #dc2626, #b91c1c);
        color: white; padding: 14px 18px; border-radius: 10px;
        font-size: 18px; font-weight: 800; text-align: center;
        border: 2px solid #fef08a; margin-bottom: 12px;
        animation: banner-flash 0.8s infinite alternate;
      }
      @keyframes banner-flash {
        from { box-shadow: 0 0 8px rgba(239,68,68,0.5); }
        to   { box-shadow: 0 0 24px rgba(239,68,68,0.95); }
      }
      .ok-banner {
        background: #064e3b; color: #d1fae5; padding: 10px 16px;
        border-radius: 10px; font-size: 15px; font-weight: 600; margin-bottom: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

hub = get_hub()

# ---------- SIDEBAR: KẾT NỐI SERIAL, API & GIẢ LẬP ----------
with st.sidebar:
    st.title("⛑️ Điều khiển Trạm Thu")

    st.subheader("1. Kết nối ESP8266 (USB Serial)")
    ports = list_serial_ports()
    port_choice = st.selectbox(
        "Cổng COM / USB",
        options=ports if ports else ["/dev/ttyUSB0"],
        help="Chọn cổng USB nối với ESP8266 Receiver",
    )
    baud_rate = st.number_input("Baudrate", value=115200, step=9600)

    c1, c2 = st.columns(2)
    if c1.button("🔌 Kết nối", use_container_width=True):
        hub.start_serial(port_choice, int(baud_rate))
    if c2.button("⛔ Ngắt", use_container_width=True):
        hub.stop_serial()

    _, _, s_conn, s_stat, _ = hub.snapshot()
    if s_conn:
        st.success(s_stat)
    else:
        st.info(s_stat)

    st.divider()
    st.subheader("2. Cài đặt Bản đồ")
    map_style = st.radio("Nền bản đồ", ["Đường phố (OSM)", "Vệ tinh (Satellite)"], horizontal=True)
    use_fallback_gps = st.checkbox(
        "Dùng tọa độ mặc định khi chưa có GPS",
        value=True,
        help="Rất hữu ích khi test trong phòng kín chưa bắt được vệ tinh GPS",
    )
    default_lat = st.number_input("Vĩ độ mặc định (Lat)", value=21.028511, format="%.6f")
    default_lon = st.number_input("Kinh độ mặc định (Lon)", value=105.804817, format="%.6f")
    auto_focus_alert = st.checkbox("Tự động zoom vào mũ cảnh báo", value=True)
    enable_sound = st.checkbox("Phát tiếng bíp cảnh báo trên web", value=False)
    offline_timeout_s = st.number_input(
        "Tự ẩn mũ mất tín hiệu sau (giây)",
        min_value=5,
        max_value=300,
        value=25,
        step=5,
        help="Mũ gửi heartbeat mỗi 10s. Quá thời gian này không có gói tin sẽ coi là đã tắt và ẩn khỏi bản đồ.",
    )
    keep_offline_alerts = st.checkbox(
        "Giữ điểm FALL/SOS trên bản đồ dù mũ tắt",
        value=False,
        help="Bật nếu muốn giữ nguyên vị trí cuối khi mũ bị vỡ/hết pin ngay sau cú ngã.",
    )

    st.divider()
    st.subheader("3. Giả lập kiểm thử nhanh (Demo)")
    if st.button("🟢 Giả lập 2 mũ bình thường", use_container_width=True):
        hub.ingest_packet({
            "node_id": 1, "mac": "AA:BB:CC:DD:EE:01", "status": 0,
            "battery_pct": 88, "battery_v": 8.05, "gps_valid": 1, "satellites": 8,
            "lat": default_lat, "lon": default_lon, "temp": 30.4, "hum": 64.0, "counter": 10,
        }, source="demo")
        hub.ingest_packet({
            "node_id": 2, "mac": "AA:BB:CC:DD:EE:02", "status": 0,
            "battery_pct": 62, "battery_v": 7.72, "gps_valid": 1, "satellites": 7,
            "lat": default_lat + 0.00045, "lon": default_lon + 0.00060, "temp": 31.1, "hum": 62.5, "counter": 10,
        }, source="demo")
    if st.button("🚨 Giả lập Mũ #1 TÉ NGÃ", use_container_width=True):
        hub.ingest_packet({
            "node_id": 1, "mac": "AA:BB:CC:DD:EE:01", "status": 1, "fall_prob": 0.94,
            "battery_pct": 87, "battery_v": 8.03, "gps_valid": 1, "satellites": 8,
            "lat": default_lat, "lon": default_lon, "temp": 30.6, "hum": 64.2, "counter": 11,
        }, source="demo")
    if st.button("🆘 Giả lập Mũ #2 KHẨN CẤP (SOS)", use_container_width=True):
        hub.ingest_packet({
            "node_id": 2, "mac": "AA:BB:CC:DD:EE:02", "status": 2, "fall_prob": 1.0,
            "battery_pct": 61, "battery_v": 7.70, "gps_valid": 1, "satellites": 7,
            "lat": default_lat + 0.00045, "lon": default_lon + 0.00060, "temp": 31.3, "hum": 62.0, "counter": 11,
        }, source="demo")
    if st.button("✅ Giả lập Hủy báo giả (Mũ #1)", use_container_width=True):
        hub.ingest_packet({
            "node_id": 1, "mac": "AA:BB:CC:DD:EE:01", "status": 3, "fall_prob": 0.0,
            "battery_pct": 87, "battery_v": 8.03, "gps_valid": 1, "satellites": 8,
            "lat": default_lat, "lon": default_lon, "temp": 30.6, "hum": 64.2, "counter": 12,
        }, source="demo")
    if st.button("🗑 Xóa danh sách mũ", use_container_width=True):
        hub.clear_all()

    st.divider()
    st.caption(f"🌐 HTTP API nhận dữ liệu:\n`POST http://localhost:{API_PORT}/api/telemetry`")
    if hub.api_error:
        st.warning(hub.api_error)


# ---------- NỘI DUNG CHÍNH (TỰ ĐỘNG CẬP NHẬT MỖI 1 GIÂY) ----------
st.title("🗺️ Hệ thống Giám sát Mũ Bảo Hộ Thông Minh (Real-Time)")


@st.fragment(run_every="1s")
def live_dashboard():
    helmets_map, events, _, _, total_pkts = hub.snapshot()
    now_ts = time.time()

    all_helmets = sorted(helmets_map.values(), key=lambda x: (not x["is_alert"], x["node_id"], x["mac"]))
    online_helmets = [h for h in all_helmets if (now_ts - h["last_seen_ts"]) <= offline_timeout_s]
    offline_helmets = [h for h in all_helmets if (now_ts - h["last_seen_ts"]) > offline_timeout_s]

    # Chỉ hiển thị các mũ đang hoạt động lên bản đồ (tùy chọn giữ lại mũ đang FALL/SOS nếu bật)
    if keep_offline_alerts:
        map_helmets = online_helmets + [h for h in offline_helmets if h["is_alert"]]
    else:
        map_helmets = online_helmets

    active_alerts = [h for h in map_helmets if h["is_alert"]]

    # Phát hiện 2 MAC khác nhau bị trùng NODE_ID trong các mũ đang online
    id_to_macs = {}
    for h in online_helmets:
        id_to_macs.setdefault(h["node_id"], set()).add(h["mac"])
    dup_ids = [nid for nid, macs in id_to_macs.items() if len(macs) > 1]
    if dup_ids:
        st.warning(
            f"⚠️ Phát hiện nhiều mũ bị **trùng `NODE_ID` ({dup_ids})** với địa chỉ MAC khác nhau! "
            "Hãy đổi `#define NODE_ID 2` trên mũ thứ 2 để dễ phân biệt."
        )

    # Banner cảnh báo nổi bật
    if active_alerts:
        names = ", ".join(f"Mũ #{h['node_id']} ({h['status_badge']})" for h in active_alerts)
        st.markdown(
            f'<div class="alert-banner">🚨 CẢNH BÁO KHẨN CẤP: {names} — KIỂM TRA VỊ TRÍ NHẤP NHÁY ĐỎ TRÊN BẢN ĐỒ!</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="ok-banner">✅ Đang trực tuyến: {len(online_helmets)} mũ · Ngoại tuyến: {len(offline_helmets)} mũ · Tổng gói nhận: {total_pkts} · Trạng thái: An toàn</div>',
            unsafe_allow_html=True,
        )

    col_map, col_info = st.columns([2.2, 1.1])

    with col_map:
        map_html = build_leaflet_html(
            helmets=map_helmets,
            default_lat=default_lat,
            default_lon=default_lon,
            use_fallback_gps=use_fallback_gps,
            auto_focus_alert=auto_focus_alert,
            enable_sound=enable_sound,
            map_style=map_style,
        )
        components.html(map_html, height=540)

    with col_info:
        st.subheader(f"Mũ đang hoạt động ({len(online_helmets)})")
        if not online_helmets:
            st.info(
                "Hiện không có mũ nào đang hoạt động.\n\n"
                "👉 Bật nguồn mũ + kết nối USB Serial ở thanh bên trái, "
                "hoặc bấm **🟢 Giả lập 2 mũ** để xem thử bản đồ!"
            )
        for h in online_helmets:
            age_s = int(now_ts - h["last_seen_ts"])
            with st.container(border=True):
                st.markdown(
                    f"**Mũ #{h['node_id']}** — {h['status_badge']}  \n"
                    f"<span style='font-size:12px;color:#94a3b8'>MAC: `{h['mac']}` · {age_s}s trước</span>",
                    unsafe_allow_html=True,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Pin", f"{h['battery_pct']}%", f"{h['battery_v']:.2f}V")
                m2.metric("Nhiệt độ", f"{h['temp']:.1f}°C" if h["temp"] > -100 else "--")
                m3.metric("Vệ tinh", f"{h['satellites']}" if h["gps_valid"] else "No fix")
                if h["status"] == 1:
                    st.caption(f"🤖 Xác suất AI phát hiện té ngã: **{h['fall_prob']*100:.1f}%**")
                if h["is_alert"]:
                    if st.button(f"✅ Xác nhận đã xử lý Mũ #{h['node_id']}", key=f"ack_{h['key']}", use_container_width=True):
                        hub.acknowledge_alert(h["key"])
                        st.rerun()

        if offline_helmets:
            with st.expander(f"⚫ Mũ đã tắt / Mất tín hiệu ({len(offline_helmets)})", expanded=False):
                for h in offline_helmets:
                    age_s = int(now_ts - h["last_seen_ts"])
                    st.caption(f"• **Mũ #{h['node_id']}** (`{h['mac']}`) — mất tín hiệu **{age_s}s** trước (đã ẩn khỏi bản đồ)")
                if st.button("🧹 Xóa danh sách mũ ngoại tuyến", use_container_width=True):
                    hub.prune_offline(offline_timeout_s)
                    st.rerun()

    st.subheader("📋 Nhật ký sự kiện gần nhất")
    if events:
        st.dataframe(events[:20], use_container_width=True, hide_index=True)
    else:
        st.caption("Chưa có sự kiện nào.")


live_dashboard()
