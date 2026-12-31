# RuView — Wi-Fi CSI Spatial Intelligence (Camera-Free)

**100% camera-free** human presence, breathing rate, multi-zone occupancy, and pure-RF activity sensing using **Wi-Fi Channel State Information (CSI)** from **ESP32-S3** and **ESP32-C3** microcontrollers, with a real-time **Python + HTML/JS Web UI**.

```mermaid
flowchart LR
    TX["ESP32-C3 / S3 TX Beacon<br/>(ESP-NOW 25 Hz)"] -. "2.4 GHz RF<br/>(through wall)" .-> RX["ESP32-S3 / C3 RX Mesh<br/>(1-6 nodes, RVCSI1 UDP :5005)"]
    RX -- "UDP :5005 (CIDR Allowlist)<br/>or USB Serial CSV" --> DSP["Per-Node DSP Pipeline<br/>AGC Norm · DC/Guard Mask<br/>Phase Sanitization · Hampel<br/>Butterworth BP · DFT Doppler"]
    SIM["Physics CSI Simulator<br/>(no hardware needed)"] --> DSP
    DSP --> FUSION["Multi-Node Fusion<br/>Zone Heatmap · Multi-Target<br/>Pure-RF Classifier (Holdout CV)"]
    FUSION --> STORE["SQLite Trends<br/>Webhooks · HA MQTT"]
    FUSION -- "Throttled WS (~16 Hz)" --> UI["Web Console<br/>Pure-RF / Pose View · Doppler<br/>Replay Scrubber · Sequence Wizard"]
```

## Capabilities (Phases 1–5)

- **ESP32-S3 & ESP32-C3 Firmware** (`firmware/`): ESP-IDF v5.x C project supporting RX CSI capture (`esp_wifi_set_csi_rx_cb()`) over compact 32-byte `RVCSI1` UDP frames + optional UART CSV, and TX ESP-NOW 25 Hz beacon mode.
- **Hardened Per-Node DSP** (`server/ruview/dsp_filters.py`, `server/ruview/signal_processing.py`):
  - Isolated per-node baseline calibration, residual delta, breathing buffer, and EMA state (prevents interleaving corruption across RX1/RX2/RX3).
  - Per-packet **AGC normalization**, **DC/guard subcarrier masking**, **linear phase sanitization** (CFO/SFO slope removal), **Hampel impulse rejection**, and **4th-order Butterworth bandpass** (`0.10–0.55 Hz`) autocorrelation breathing estimation.
  - Real-time **Hann-windowed DFT Doppler spectrum** (`0.1–5.0 Hz`) + packet-loss %, sequence gap, jitter (ms), AGC jump, and subcarrier mismatch diagnostics.
- **Multi-Node Mesh & Pure-RF Intelligence**:
  - Draggable TX/RX room layout (`room_layout.json`), weighted TX→RX link localization, **10×7 Fresnel zone heatmap**, and 8-neighbor NMS **multi-target tracking** (`T1`, `T2`, ...).
  - **Guided single-label & 5-step sequence capture wizard** (zero cameras!) with session notes and JSONL recording/replay (pause, speed `0.5×–4×`, scrubber).
  - Pure-Python **RF Activity Classifier** with DFT Doppler band energies, **temporal block holdout validation**, **confusion matrix**, and per-class F1 scores (trained in a background thread so WebSockets never stall).
- **Local-First Operations & Security**:
  - Pure-stdlib **SQLite longitudinal history** (`data/ruview_history.db`) with 60-minute rolling occupancy, Avg BPM, peak motion, fall alerts, and sparkline trends.
  - **HTTP webhooks** (with event filters & Test button), **Home Assistant MQTT autodiscovery** JSON export & live `paho-mqtt` publisher (optional), and **UDP `:5005` CIDR subnet allowlist** editor.
  - **Decoupled UI broadcast throttling** (~16 Hz cap) + toggle between **Pure-RF Fresnel View** and stylized **COCO-17 Pose overlay**.

## Quick Start (Simulator Mode — No Hardware Required)

```bash
cd server
pip install -r requirements.txt
python3 run.py --mode sim --port 8080
```

Or with Docker:

```bash
docker build -t ruview .
docker run -p 8080:8080 -p 5005:5005/udp ruview
```

## Live Hardware Mode (ESP32-S3 / ESP32-C3)

1. Flash firmware in [`firmware/`](firmware/README.md) with ESP-IDF v5.1+:
   - `idf.py set-target esp32s3` (recommended for RX) or `idf.py set-target esp32c3` (TX Beacon or RX)
   - `idf.py menuconfig` → **RuView CSI Node Configuration**
   - `idf.py build flash monitor`
2. Start the host server:
   ```bash
   python3 server/run.py --mode udp --udp-port 5005 --port 8080
   ```
   (Optional extras: `pip install ".[serial,mqtt]"` for USB serial CSV capture and live MQTT publishing.)
3. Leave the room empty and click **Calibrate** in the Web UI to establish isolated per-node baselines.

## Project Layout

```text
ruview/
├── .github/workflows/ci.yml  # GitHub Actions CI (pytest on Python 3.12)
├── Dockerfile
├── pyproject.toml
├── firmware/                 # ESP-IDF v5.x C project (ESP32-S3 & ESP32-C3)
├── server/
│   ├── run.py
│   ├── requirements.txt
│   └── ruview/
│       ├── protocol.py       # RVCSI1 binary UDP + Espressif CSI_DATA CSV
│       ├── dsp_filters.py    # AGC norm, subcarrier mask, Hampel, Butterworth, DFT
│       ├── signal_processing.py  # Per-node DSP pipeline, fusion & diagnostics
│       ├── room_layout.py    # Persistence, link localization & Fresnel heatmap
│       ├── multi_target.py   # 2D heatmap NMS peaks & persistent track IDs
│       ├── rf_classifier.py  # Pure-RF features, holdout CV & confusion matrix
│       ├── history_store.py  # SQLite longitudinal telemetry & events store
│       ├── integrations.py   # Webhooks + live Home Assistant MQTT publisher
│       ├── security.py       # UDP :5005 CIDR subnet allowlist
│       ├── serial_reader.py  # Optional USB/UART CSI_DATA reader
│       ├── simulator.py      # Physics-inspired 56-subcarrier CSI generator
│       └── app.py            # FastAPI server, throttled WS hub & replay engine
├── web/                      # Zero-build Vanilla HTML/CSS/JS console
└── tests/                    # Unit tests (protocol, DSP, Phases 2–5)
```

## Testing

```bash
pytest -v tests/
```
