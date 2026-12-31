# RuView — Wi-Fi CSI Spatial Intelligence & Pose Estimation

Camera-free human presence, breathing, and rough pose estimation using **Wi-Fi Channel State Information (CSI)** from **ESP32-S3** and **ESP32-C3** microcontrollers, with a real-time **Python + HTML/JS Web UI**.

```mermaid
flowchart LR
    TX["ESP32-C3 / S3 TX Beacon<br/>(ESP-NOW 25 Hz)"] -. "2.4 GHz RF<br/>(through wall)" .-> RX["ESP32-S3 / C3 RX Node(s)<br/>esp_wifi_set_csi_rx_cb"]
    RX -- "RVCSI1 UDP :5005<br/>or Serial CSV" --> DSP["Python Host Server<br/>Phase Sanitization · Baseline<br/>Breathing · Rough Pose"]
    SIM["Physics CSI Simulator<br/>(no hardware needed)"] --> DSP
    DSP -- "WebSocket /ws/telemetry" --> UI["Web Console<br/>Fresnel Field · COCO-17<br/>Spectrum · Waterfall · Phase"]
```

## Quick Start (Simulator Mode — No Hardware Required)

```bash
cd /home/antigravity/ruview/server
python3 run.py --mode sim --port 8080
```

Then open the live console in your browser on port `8080`. Switch scenarios (`Walking`, `Breathing`, `Standing`, `Sitting`, `Waving`, `Lying Down`, `Empty Room`), toggle **Wall attenuation**, click **Calibrate Baseline**, and test **Record** to save raw JSONL CSI captures into `recordings/`.

## Live Hardware Mode (ESP32-S3 / ESP32-C3)

1. Flash firmware in [`firmware/`](firmware/README.md) using ESP-IDF v5.1+:
   - `idf.py set-target esp32s3` (recommended for RX) or `idf.py set-target esp32c3` (great for TX Beacon or RX)
   - `idf.py menuconfig` → **RuView CSI Node Configuration** (set Wi-Fi SSID/password, host IP, UDP port `5005`, node ID, and role)
   - `idf.py build flash monitor`
2. Start the host server in UDP mode:
   ```bash
   cd server
   python3 run.py --mode udp --udp-port 5005 --port 8080
   ```
3. In the Web UI, leave the room empty and click **Calibrate Baseline**.

## Project Layout

```text
ruview/
├── firmware/                 # ESP-IDF v5.x C project (ESP32-S3 & ESP32-C3)
│   ├── CMakeLists.txt
│   ├── sdkconfig.defaults
│   ├── main/main.c           # CSI RX UDP/CSV streamer & ESP-NOW TX beacon
│   ├── main/Kconfig.projbuild
│   └── README.md
├── server/                   # Python 3.12 FastAPI + WebSocket + DSP pipeline
│   ├── run.py
│   ├── requirements.txt
│   └── ruview/
│       ├── protocol.py       # RVCSI1 binary UDP + Espressif CSI_DATA CSV parser
│       ├── signal_processing.py  # Phase sanitization, presence, breathing BPM, pose
│       ├── simulator.py      # 56-subcarrier OFDM CSI synthetic generator
│       └── app.py            # FastAPI server, UDP listener, JSONL recorder
├── web/                      # Zero-build Vanilla HTML/CSS/JS console
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── tests/                    # Unit tests for protocol & DSP accuracy
    ├── test_protocol.py
    └── test_signal_processing.py
```

## Notes on Real-World Capabilities

- **Presence & Motion Detection**: Physically robust on a single ESP32-S3/C3 link once calibrated against an empty-room baseline.
- **Breathing Rate (0.1–0.5 Hz / 6–32 BPM)**: Achievable when a subject is stationary near the TX–RX Fresnel zone.
- **Rough Pose Estimation (17-keypoint COCO)**: The built-in `HeuristicPoseEstimator` maps CSI energy, variance, and subcarrier imbalance to a rough posture skeleton. For accurate multi-joint through-wall pose, capture synchronized CSI + camera labels with **Record** and plug a trained PyTorch/ONNX model (e.g., WiFlow / DensePose) into the estimator interface in `server/ruview/signal_processing.py`.
