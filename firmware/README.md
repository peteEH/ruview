# RuView ESP32-S3 / ESP32-C3 CSI Firmware

ESP-IDF v5.x firmware that captures 2.4 GHz Wi-Fi Channel State Information (CSI) on **ESP32-S3** and **ESP32-C3** boards and streams compact `RVCSI1` UDP packets (and optional Espressif `CSI_DATA` CSV over USB/UART) to the RuView host server.

## Hardware Roles

| Role | Recommended Chip | Purpose |
|------|-----------------|---------|
| **RX Node** (`RUVIEW_ROLE_RX_NODE`) | ESP32-S3 (preferred) or ESP32-C3 | Connects to Wi-Fi, runs `esp_wifi_set_csi_rx_cb()`, streams CSI over UDP `:5005` |
| **TX Beacon** (`RUVIEW_ROLE_TX_BEACON`) | ESP32-C3 or ESP32-S3 | Broadcasts steady ESP-NOW frames at 25 Hz on a fixed 2.4 GHz channel |

> **Tip:** Place the TX Beacon and RX Node(s) across the room or on opposite sides of a wall/doorway. Use 2–4 RX nodes for better spatial coverage.

## Build & Flash

Requires [ESP-IDF v5.1+](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/get-started/).

```bash
cd firmware

# Choose your board target:
idf.py set-target esp32s3
# or:
# idf.py set-target esp32c3

# Configure Wi-Fi SSID/password, host IP, node ID, and role:
idf.py menuconfig

# Build, flash, and monitor:
idf.py build flash monitor
```

## Packet Format (`RVCSI1`)

Little-endian 32-byte header followed by `iq_len` signed `int8` bytes (`[I0, Q0, I1, Q1, ...]`):

| Offset | Size | Field | Description |
|--------|------|-------|-------------|
| 0 | 6 | `magic` | ASCII `"RVCSI1"` |
| 6 | 1 | `node_id` | Sensor node ID (1–255) |
| 7 | 1 | `channel` | 2.4 GHz Wi-Fi channel |
| 8 | 4 | `seq` | Sequence counter (`uint32`) |
| 12 | 8 | `ts_us` | Timestamp in microseconds (`uint64`) |
| 20 | 1 | `rssi` | Received signal strength, dBm (`int8`) |
| 21 | 1 | `noise_floor` | RF noise floor, dBm (`int8`) |
| 22 | 1 | `sig_mode` | `0` = 11b/g, `1` = HT (11n) |
| 23 | 1 | `bw` | `0` = 20 MHz, `1` = 40 MHz |
| 24 | 6 | `mac` | Transmitter MAC address |
| 30 | 2 | `iq_len` | Number of following `int8` bytes |
| 32 | `iq_len` | `iq` | Interleaved `I, Q` subcarrier samples |

## Real-Hardware Bench Checklist

- **Match Wi-Fi channel:** Lock your 2.4 GHz router to a fixed channel (e.g., `6`) and match `RUVIEW_WIFI_CHANNEL` on the TX Beacon.
- **Unique node IDs:** Set `RUVIEW_NODE_ID` to `1`, `2`, `3`, ... on each RX board.
- **Promiscuous mode:** Enabled by default (`RUVIEW_PROMISCUOUS_MODE=y`) so RX nodes reliably capture broadcast ESP-NOW beacon frames.
- **TX MAC filter:** At boot, the TX Beacon logs its own MAC (`TX Beacon MAC: xx:xx:xx:xx:xx:xx`). Paste it into `RUVIEW_FILTER_TX_MAC` (firmware) or into the **TX MAC Filter** box in the RuView Web UI so neighbor Wi-Fi traffic never mixes into your baseline.
- **Firewall & LAN:** Set `RUVIEW_HOST_IP` to your PC's LAN IPv4 (not `127.0.0.1`), disable AP/client isolation, and allow **inbound UDP port `5005`**.
