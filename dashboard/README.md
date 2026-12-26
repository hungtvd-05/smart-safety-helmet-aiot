# Real-Time Monitoring Dashboard (Streamlit + Leaflet.js)

Workstation monitoring web application (`app.py`) receiving multi-helmet telemetry from the ESP8266 Gateway over USB Serial (`115200 bps`) or HTTP REST API (`POST http://localhost:5050/api/telemetry`).

## Features
- **Thread-Safe `TelemetryHub`:** Background serial listener (supports both `pyserial` and native Linux `termios`) running alongside a `ThreadingHTTPServer` REST API on port `5050`.
- **Interactive `Leaflet.js` Map:** OpenStreetMap & Esri Satellite basemaps, auto-zoom and pulsing **red radar alert** on `FALL` (`status = 1`) or `SOS` (`status = 2`), Google Maps rescue link, and alert acknowledgement button.
- **Smooth Local Refresh:** `@st.fragment(run_every="1s")` updates cards, map, and event log without full-page reloads; automatically hides powered-off helmets after `25s` timeout.
- **Built-in Demo Mode:** Simulate normal helmets, Fall alert, SOS emergency, and false-alarm cancellation directly from the sidebar without hardware attached.

## Run
```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```
