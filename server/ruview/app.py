"""FastAPI host server for RuView: live ESP32 CSI, multi-node mesh, serial CSV, and replay."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .history_store import HistoryStore
from .integrations import IntegrationManager, build_home_assistant_discovery
from .protocol import CSIFrame, decode_rvcsi_packet, parse_csi_csv_line
from .rf_classifier import VALID_LABELS
from .room_layout import DEFAULT_LAYOUT, load_layout, save_layout
from .security import TXMacFilter, UDPAllowlist
from .serial_reader import SerialCSIReader, list_serial_ports
from .signal_processing import CSIPipeline
from .simulator import SCENARIOS, CSISimulator

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
WEB_DIR = ROOT_DIR / "web"
RECORDINGS_DIR = ROOT_DIR / "recordings"
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = MODELS_DIR / "rf_classifier.json"
HISTORY_DB_PATH = DATA_DIR / "ruview_history.db"
INTEGRATIONS_PATH = DATA_DIR / "integrations.json"
LAYOUT_PATH = ROOT_DIR / "room_layout.json"


class ModeRequest(BaseModel):
    mode: str  # "sim" | "udp" | "serial" | "replay"
    udp_port: Optional[int] = None
    serial_port: Optional[str] = None
    baudrate: Optional[int] = None


class ScenarioRequest(BaseModel):
    scenario: str
    through_wall: Optional[bool] = None


class ConfigRequest(BaseModel):
    presence_threshold: Optional[float] = None
    through_wall: Optional[bool] = None
    sim_nodes: Optional[int] = None


class SerialConnectRequest(BaseModel):
    port: str
    baudrate: int = 921600
    node_id: int = 1


class ReplayStartRequest(BaseModel):
    file: str
    speed: float = 1.0
    loop: bool = True


class GuidedCaptureRequest(BaseModel):
    label: str
    duration_s: float = 6.0


class TrainRequest(BaseModel):
    bootstrap: bool = True


class AllowlistRequest(BaseModel):
    cidrs: List[str]


class TXMacFilterRequest(BaseModel):
    macs: List[str]


class UDPProtocol(asyncio.DatagramProtocol):
    """Asyncio UDP listener for binary RVCSI1 frames from allowlisted ESP32-S3/C3 nodes."""

    def __init__(self, on_frame, allowlist: UDPAllowlist) -> None:
        self._on_frame = on_frame
        self._allowlist = allowlist

    def datagram_received(self, data: bytes, addr) -> None:
        sender_ip = addr[0] if addr else ""
        if not self._allowlist.is_allowed(sender_ip):
            return
        frame = decode_rvcsi_packet(data)
        if frame is not None:
            self._on_frame(frame)


def _safe_recording_path(name: str) -> Optional[Path]:
    """Prevent path traversal when accessing saved recording files."""
    if not name or "/" in name or "\\" in name or ".." in name or not name.endswith(".jsonl"):
        return None
    p = (RECORDINGS_DIR / name).resolve()
    try:
        p.relative_to(RECORDINGS_DIR.resolve())
    except ValueError:
        return None
    return p


class RuViewRuntime:
    """Coordinates ingress (sim/udp/serial/replay), multi-node DSP, recording, and WS hub."""

    def __init__(
        self,
        mode: str = "sim",
        udp_host: str = "0.0.0.0",
        udp_port: int = 5005,
        serial_port: str = "/dev/ttyUSB0",
        baudrate: int = 921600,
    ) -> None:
        self.mode = mode
        self.udp_host = udp_host
        self.udp_port = udp_port
        self.serial_port = serial_port
        self.baudrate = baudrate

        self.layout: dict = load_layout(LAYOUT_PATH)
        self.sim_nodes: int = 3  # 1 or 3 RX nodes in simulator mode
        self.simulator = CSISimulator()
        self.pipeline = CSIPipeline()
        self.clients: Set[WebSocket] = set()
        self._frame_queue: asyncio.Queue[CSIFrame] = asyncio.Queue(maxsize=128)
        self._tasks: list[asyncio.Task] = []
        self._udp_transport: Optional[asyncio.DatagramTransport] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._running = False

        # Serial CSV reader
        self.serial_reader = SerialCSIReader(on_frame=self._on_serial_frame_threadsafe)

        # Recording state
        self._recording_file = None
        self.recording_path: Optional[str] = None
        self.recording_frames = 0

        # Guided pure-RF labeling state (single or multi-step sequence wizard)
        self.guided_label: Optional[str] = None
        self.guided_end_ts: float = 0.0
        self.guided_queue: List[tuple[str, float]] = []
        self.guided_notes: str = ""
        self.pipeline.rf_classifier.load(MODEL_PATH)

        # Phase 4/5: SQLite history, webhook/HA MQTT integrations, UDP CIDR allowlist
        self.history = HistoryStore(HISTORY_DB_PATH, sample_interval_s=1.5)
        self.integrations = IntegrationManager(INTEGRATIONS_PATH)
        self.allowlist = UDPAllowlist()
        self.tx_mac_filter = TXMacFilter()
        self.pipeline.on_event = self._on_pipeline_event

        # Replay & UI broadcast throttling state
        self.replay_file: Optional[str] = None
        self.replay_records: List[dict] = []
        self.replay_index: int = 0
        self.replay_speed: float = 1.0
        self.replay_loop: bool = True
        self.replay_paused: bool = False
        self.ui_max_hz: float = 16.0
        self._last_broadcast_ts: float = 0.0

        self.started_at = time.time()

    def _on_pipeline_event(self, ev: dict) -> None:
        self.history.record_event(ev)
        self.integrations.dispatch_event(ev)

    def _on_serial_frame_threadsafe(self, frame: CSIFrame) -> None:
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._enqueue_external_frame, frame)

    def seed_baseline(self) -> None:
        """Warm up empty-room baselines for all sim nodes so initial telemetry is calibrated."""
        prev_scenario = self.simulator.scenario
        self.simulator.set_scenario("empty")
        t0 = time.time() - 3.0
        for nid in (1, 2, 3):
            for i in range(25):
                frame = self.simulator.next_frame(node_id=nid, ts_override=t0 + i * 0.05, node_gain=1.0)
                if i == 0:
                    self.pipeline.process_frame(frame, hint_pose="empty", layout=self.layout)
                else:
                    self.pipeline.process_frame(frame, hint_pose="empty", layout=self.layout)
        self.pipeline.start_calibration(25)
        for nid in (1, 2, 3):
            for i in range(25):
                frame = self.simulator.next_frame(node_id=nid, ts_override=t0 + 1.3 + i * 0.05, node_gain=1.0)
                self.pipeline.process_frame(frame, hint_pose="empty", layout=self.layout)
        self.simulator.set_scenario(prev_scenario)

    async def start(self) -> None:
        self._running = True
        self._loop = asyncio.get_running_loop()
        if self.mode == "sim":
            self.seed_baseline()
        self._tasks.append(asyncio.create_task(self._sim_loop()))
        self._tasks.append(asyncio.create_task(self._replay_loop()))
        self._tasks.append(asyncio.create_task(self._dispatch_loop()))
        await self._start_udp()

    async def stop(self) -> None:
        self._running = False
        self.stop_recording()
        self.serial_reader.stop()
        self.integrations.stop_mqtt()
        if self._udp_transport is not None:
            self._udp_transport.close()
            self._udp_transport = None
        for task in self._tasks:
            task.cancel()
        self._tasks.clear()
        self.history.close()

    async def _start_udp(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            transport, _ = await loop.create_datagram_endpoint(
                lambda: UDPProtocol(self._enqueue_external_frame, self.allowlist),
                local_addr=(self.udp_host, self.udp_port),
            )
            self._udp_transport = transport
        except OSError:
            self._udp_transport = None

    def _enqueue_external_frame(self, frame: CSIFrame) -> None:
        if self.mode not in {"udp", "serial"}:
            return
        if not self.tx_mac_filter.check(frame.mac):
            return
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self._frame_queue.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    def _sim_node_gains(self, t: float) -> Dict[int, float]:
        """Compute smooth per-node disturbance weights simulating subject position in mesh."""
        if self.sim_nodes <= 1:
            return {1: 1.0}
        if self.simulator.scenario == "walking":
            phase = math.sin(t * 0.65)
            return {
                1: 0.85 + 0.25 * math.cos(t * 0.65),
                2: max(0.35, 0.72 + 0.45 * phase),
                3: max(0.35, 0.72 - 0.45 * phase),
            }
        return {1: 1.0, 2: 0.78, 3: 0.68}

    async def _sim_loop(self) -> None:
        idx = 0
        while self._running:
            if self.mode == "sim":
                rx_nodes = self.layout.get("rx_nodes", [{"id": 1}])
                active_ids = [int(n["id"]) for n in rx_nodes[: self.sim_nodes]] or [1]
                node_id = active_ids[idx % len(active_ids)]
                idx += 1

                gains = self._sim_node_gains(time.monotonic())
                frame = self.simulator.next_frame(
                    node_id=node_id,
                    node_gain=gains.get(node_id, 1.0),
                )
                hint = self.simulator.scenario
                telemetry = self.pipeline.process_frame(frame, hint_pose=hint, layout=self.layout)
                self._record_if_active(frame, telemetry)
                await self._broadcast(telemetry)
                await asyncio.sleep(1.0 / self.simulator.sample_rate_hz)
            else:
                await asyncio.sleep(0.1)

    async def _replay_loop(self) -> None:
        while self._running:
            if self.mode == "replay" and self.replay_records and not self.replay_paused:
                if self.replay_index >= len(self.replay_records):
                    if self.replay_loop:
                        self.replay_index = 0
                    else:
                        self.mode = "sim"
                        await asyncio.sleep(0.1)
                        continue
                rec = self.replay_records[self.replay_index]
                self.replay_index += 1
                raw = rec.get("raw", {})
                if raw and "iq" in raw:
                    frame = CSIFrame(
                        node_id=int(raw.get("node_id", 1)),
                        channel=int(raw.get("channel", 6)),
                        seq=int(raw.get("seq", self.replay_index)),
                        ts_us=int(raw.get("ts_us", int(time.time() * 1e6))),
                        rssi=int(raw.get("rssi", -60)),
                        noise_floor=int(raw.get("noise_floor", -92)),
                        sig_mode=int(raw.get("sig_mode", 1)),
                        bw=int(raw.get("bw", 0)),
                        mac=str(raw.get("mac", "00:00:00:00:00:00")),
                        iq=[int(v) for v in raw["iq"]],
                        received_at=time.time(),
                    )
                    hint = rec.get("scenario")
                    telemetry = self.pipeline.process_frame(
                        frame, hint_pose=hint, layout=self.layout
                    )
                    await self._broadcast(telemetry)
                await asyncio.sleep(max(0.015, 0.05 / max(0.25, self.replay_speed)))
            else:
                await asyncio.sleep(0.10)

    async def _dispatch_loop(self) -> None:
        while self._running:
            try:
                frame = await asyncio.wait_for(self._frame_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            telemetry = self.pipeline.process_frame(frame, layout=self.layout)
            self._record_if_active(frame, telemetry)
            await self._broadcast(telemetry)

    def _enrich(self, telemetry: dict) -> dict:
        guided_rem = 0.0
        if self.guided_label is not None:
            guided_rem = max(0.0, round(self.guided_end_ts - time.time(), 1))
        return {
            **telemetry,
            "mode": self.mode,
            "sim_nodes": self.sim_nodes,
            "layout": self.layout,
            "scenario": self.simulator.scenario if self.mode == "sim" else None,
            "through_wall": self.layout.get("wall_enabled", True),
            "recording": self.recording_path is not None,
            "recording_frames": self.recording_frames,
            "guided": {
                "active": self.guided_label is not None,
                "label": self.guided_label,
                "remaining_s": guided_rem,
                "queue_remaining": len(self.guided_queue),
            },
            "rf_model": self.pipeline.rf_classifier.summary(),
            "security": self.allowlist.status(),
            "tx_mac_filter": self.tx_mac_filter.status(),
            "integrations": self.integrations.status(),
            "history_summary": self.history.summary(minutes=60),
            "replay": {
                "active": self.mode == "replay",
                "paused": self.replay_paused,
                "speed": self.replay_speed,
                "file": self.replay_file,
                "index": self.replay_index,
                "total": len(self.replay_records),
            },
        }

    async def _broadcast(self, telemetry: dict) -> None:
        self.history.maybe_record_telemetry(telemetry)
        self.integrations.publish_state(telemetry)
        if not self.clients:
            return
        now_m = time.monotonic()
        min_gap = 1.0 / max(1.0, self.ui_max_hz)
        if (now_m - self._last_broadcast_ts) < min_gap:
            return
        self._last_broadcast_ts = now_m
        payload = json.dumps(self._enrich(telemetry))
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def _record_if_active(self, frame: CSIFrame, telemetry: dict) -> None:
        if self._recording_file is None:
            return
        label = self.guided_label or (self.simulator.scenario if self.mode == "sim" else None)
        record = {
            "raw": frame.to_raw_dict(),
            "present": telemetry["present"],
            "pose": telemetry["pose"],
            "breathing_bpm": telemetry["breathing_bpm"],
            "rf_features": telemetry.get("rf_features"),
            "label": label,
            "notes": self.guided_notes or None,
            "scenario": self.simulator.scenario if self.mode == "sim" else None,
        }
        self._recording_file.write(json.dumps(record) + "\n")
        self._recording_file.flush()
        self.recording_frames += 1

        if self.guided_label is not None and time.time() >= self.guided_end_ts:
            finished_label = self.guided_label
            if self.guided_queue:
                next_label, next_dur = self.guided_queue.pop(0)
                self.guided_label = next_label
                self.guided_end_ts = time.time() + next_dur
                if self.mode == "sim" and next_label in SCENARIOS:
                    self.simulator.set_scenario(next_label)
                self.pipeline._log_event(
                    "training",
                    f"Sequence step: {finished_label} → {next_label} ({int(next_dur)}s)",
                    time.time(),
                    "info",
                )
            else:
                info = self.stop_recording()
                self.guided_label = None
                self.guided_end_ts = 0.0
                if info:
                    self.pipeline._log_event(
                        "training",
                        f"Guided capture saved: {info['file']} ({info['frames']} frames)",
                        time.time(),
                        "ok",
                    )

    def start_recording(self, prefix: Optional[str] = None) -> str:
        if self._recording_file is not None and self.recording_path is not None:
            return self.recording_path
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        stem = prefix if prefix else f"csi_{self.mode}"
        path = RECORDINGS_DIR / f"{stem}_{ts}.jsonl"
        self._recording_file = open(path, "a", encoding="utf-8")
        self.recording_path = path.name
        self.recording_frames = 0
        return self.recording_path

    def start_guided_capture(self, label: str, duration_s: float = 6.0, notes: str = "") -> str:
        if label not in VALID_LABELS:
            raise ValueError(f"Unsupported label: {label}")
        if self._recording_file is not None:
            self.stop_recording()
        dur = max(2.0, min(60.0, float(duration_s)))
        self.guided_queue = []
        self.guided_notes = notes.strip()[:120]
        self.guided_label = label
        self.guided_end_ts = time.time() + dur
        filename = self.start_recording(prefix=f"labeled_{label}")
        self.pipeline._log_event(
            "training", f"Guided RF capture started: {label} ({int(dur)}s)", time.time(), "info"
        )
        return filename

    def start_guided_sequence(
        self, labels: List[str], duration_s: float = 5.0, notes: str = ""
    ) -> str:
        clean = [lbl for lbl in labels if lbl in VALID_LABELS]
        if not clean:
            raise ValueError("No valid labels supplied for guided sequence")
        if self._recording_file is not None:
            self.stop_recording()
        dur = max(2.0, min(30.0, float(duration_s)))
        first = clean[0]
        self.guided_queue = [(lbl, dur) for lbl in clean[1:]]
        self.guided_notes = notes.strip()[:120]
        self.guided_label = first
        self.guided_end_ts = time.time() + dur
        if self.mode == "sim" and first in SCENARIOS:
            self.simulator.set_scenario(first)
        filename = self.start_recording(prefix="sequence_rf")
        self.pipeline._log_event(
            "training",
            f"Sequence wizard started: {len(clean)} steps ({int(dur)}s each)",
            time.time(),
            "info",
        )
        return filename

    def stop_recording(self) -> Optional[dict]:
        if self._recording_file is None:
            return None
        self._recording_file.close()
        self._recording_file = None
        info = {"file": self.recording_path, "frames": self.recording_frames}
        self.recording_path = None
        self.guided_label = None
        self.guided_end_ts = 0.0
        self.guided_queue = []
        self.guided_notes = ""
        return info

    def train_rf_model(self, bootstrap: bool = True) -> dict:
        """Train pure-RF classifier from labeled JSONL captures (and optional sim bootstrap)."""
        samples: List[tuple[str, List[float]]] = []
        if RECORDINGS_DIR.exists():
            for path in sorted(RECORDINGS_DIR.glob("*.jsonl")):
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        for line in fh:
                            line = line.strip()
                            if not line:
                                continue
                            rec = json.loads(line)
                            lbl = rec.get("label") or rec.get("scenario")
                            feats = rec.get("rf_features")
                            if lbl in VALID_LABELS and isinstance(feats, list) and len(feats) == 10:
                                samples.append((lbl, [float(v) for v in feats]))
                except Exception:
                    continue

        if bootstrap and len(samples) < 30:
            # Generate pure-RF feature samples across scenarios using a temporary calibrated pipeline
            sim = CSISimulator(num_subcarriers=56, seed=7)
            pipe = CSIPipeline()
            t = 1000.0
            sim.set_scenario("empty")
            pipe.start_calibration(35)
            for _ in range(38):
                t += 0.05
                pipe.process_frame(sim.next_frame(node_id=1, ts_override=t), hint_pose="empty")
            for lbl in ("empty", "breathing", "standing", "sitting", "walking", "waving", "lying"):
                sim.set_scenario(lbl)
                for i in range(45):
                    t += 0.05
                    out = pipe.process_frame(
                        sim.next_frame(node_id=1, ts_override=t), hint_pose=lbl
                    )
                    if i >= 10:
                        samples.append((lbl, out["rf_features"]))

        summary = self.pipeline.rf_classifier.fit(samples)
        self.pipeline.rf_classifier.save(MODEL_PATH)
        self.pipeline._log_event(
            "training",
            f"RF classifier trained ({summary['total_samples']} samples, VAL {int(summary['val_accuracy']*100)}% / TR {int(summary['train_accuracy']*100)}%)",
            time.time(),
            "ok",
        )
        return summary

    def load_replay(self, filename: str, speed: float = 1.0, loop: bool = True) -> tuple[bool, str]:
        path = _safe_recording_path(filename)
        if path is None or not path.exists():
            return False, "Recording not found"
        records: List[dict] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if not records:
            return False, "Recording file is empty"
        self.replay_file = path.name
        self.replay_records = records
        self.replay_index = 0
        self.replay_speed = max(0.25, min(4.0, float(speed)))
        self.replay_loop = bool(loop)
        self.mode = "replay"
        return True, f"Replaying {path.name} ({len(records)} frames)"

    def stop_replay(self) -> None:
        self.replay_file = None
        self.replay_records = []
        self.replay_index = 0
        if self.mode == "replay":
            self.mode = "sim"

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "sim_nodes": self.sim_nodes,
            "udp_port": self.udp_port,
            "udp_listening": self._udp_transport is not None,
            "serial": self.serial_reader.status(),
            "layout": self.layout,
            "scenario": self.simulator.scenario,
            "scenarios": SCENARIOS,
            "through_wall": self.layout.get("wall_enabled", True),
            "presence_threshold": self.pipeline.presence_threshold,
            "calibrating": self.pipeline.is_calibrating,
            "cal_progress": self.pipeline.calibration_progress,
            "recording": self.recording_path is not None,
            "recording_file": self.recording_path,
            "recording_frames": self.recording_frames,
            "replay": {
                "active": self.mode == "replay",
                "file": self.replay_file,
                "index": self.replay_index,
                "total": len(self.replay_records),
            },
            "clients": len(self.clients),
            "uptime_s": round(time.time() - self.started_at, 1),
        }


def create_app(
    mode: str = "sim",
    udp_host: str = "0.0.0.0",
    udp_port: int = 5005,
) -> FastAPI:
    runtime = RuViewRuntime(mode=mode, udp_host=udp_host, udp_port=udp_port)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(title="RuView — Wi-Fi CSI Spatial Intelligence", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/api/status")
    async def get_status() -> dict:
        return runtime.status()

    @app.post("/api/mode")
    async def set_mode(req: ModeRequest) -> dict:
        if req.mode not in {"sim", "udp", "serial", "replay"}:
            raise HTTPException(status_code=400, detail="mode must be sim, udp, serial, or replay")
        runtime.mode = req.mode
        return runtime.status()

    @app.post("/api/scenario")
    async def set_scenario(req: ScenarioRequest) -> dict:
        if not runtime.simulator.set_scenario(req.scenario):
            raise HTTPException(status_code=400, detail=f"Unknown scenario: {req.scenario}")
        if req.through_wall is not None:
            runtime.simulator.through_wall = req.through_wall
            runtime.layout["wall_enabled"] = req.through_wall
        return runtime.status()

    @app.post("/api/calibrate")
    async def calibrate() -> dict:
        runtime.pipeline.start_calibration(num_frames=50)
        return {"ok": True, "calibrating": True, "target_frames": 50}

    @app.get("/api/config")
    async def get_config() -> dict:
        return {
            "presence_threshold": runtime.pipeline.presence_threshold,
            "through_wall": runtime.layout.get("wall_enabled", True),
            "sim_nodes": runtime.sim_nodes,
            "agc_enabled": runtime.pipeline.agc_enabled,
            "mask_null_subcarriers": runtime.pipeline.mask_null_subcarriers,
        }

    @app.post("/api/config")
    async def update_config(req: ConfigRequest) -> dict:
        if req.presence_threshold is not None:
            runtime.pipeline.presence_threshold = max(0.05, min(0.95, req.presence_threshold))
        if req.through_wall is not None:
            runtime.simulator.through_wall = req.through_wall
            runtime.layout["wall_enabled"] = req.through_wall
        if req.sim_nodes is not None:
            runtime.sim_nodes = 1 if req.sim_nodes <= 1 else 3
        if req.agc_enabled is not None:
            runtime.pipeline.agc_enabled = req.agc_enabled
        if req.mask_null_subcarriers is not None:
            runtime.pipeline.mask_null_subcarriers = req.mask_null_subcarriers
        return await get_config()

    # Room layout API
    @app.get("/api/layout")
    async def get_layout() -> dict:
        return runtime.layout

    @app.post("/api/layout")
    async def update_layout(body: dict) -> dict:
        runtime.layout = save_layout(LAYOUT_PATH, body)
        runtime.simulator.through_wall = bool(runtime.layout.get("wall_enabled", True))
        return runtime.layout

    @app.post("/api/layout/reset")
    async def reset_layout() -> dict:
        runtime.layout = save_layout(LAYOUT_PATH, DEFAULT_LAYOUT)
        return runtime.layout

    # Serial CSV reader API
    @app.get("/api/serial/ports")
    async def get_serial_ports() -> dict:
        return {
            "ports": list_serial_ports(),
            "status": runtime.serial_reader.status(),
        }

    @app.post("/api/serial/connect")
    async def connect_serial(req: SerialConnectRequest) -> dict:
        ok, msg = runtime.serial_reader.start(req.port, baudrate=req.baudrate, node_id=req.node_id)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        runtime.mode = "serial"
        return {"ok": True, "message": msg, "status": runtime.serial_reader.status()}

    @app.post("/api/serial/disconnect")
    async def disconnect_serial() -> dict:
        runtime.serial_reader.stop()
        if runtime.mode == "serial":
            runtime.mode = "sim"
        return {"ok": True, "status": runtime.serial_reader.status()}

    # Recording & Replay API
    @app.post("/api/recording/start")
    async def start_recording() -> dict:
        filename = runtime.start_recording()
        return {"recording": True, "file": filename}

    @app.post("/api/recording/stop")
    async def stop_recording() -> dict:
        info = runtime.stop_recording()
        return {"recording": False, "saved": info}

    @app.get("/api/recordings")
    async def list_recordings() -> dict:
        if not RECORDINGS_DIR.exists():
            return {"recordings": []}
        files = sorted(
            (
                {
                    "name": p.name,
                    "size_bytes": p.stat().st_size,
                    "modified": p.stat().st_mtime,
                }
                for p in RECORDINGS_DIR.glob("*.jsonl")
            ),
            key=lambda x: x["modified"],
            reverse=True,
        )
        return {"recordings": files}

    @app.get("/api/recordings/{name}")
    async def download_recording(name: str) -> FileResponse:
        path = _safe_recording_path(name)
        if path is None or not path.exists():
            raise HTTPException(status_code=404, detail="Recording not found")
        return FileResponse(str(path), filename=path.name, media_type="application/x-ndjson")

    @app.delete("/api/recordings/{name}")
    async def delete_recording(name: str) -> dict:
        path = _safe_recording_path(name)
        if path is None or not path.exists():
            raise HTTPException(status_code=404, detail="Recording not found")
        if runtime.replay_file == path.name:
            runtime.stop_replay()
        path.unlink()
        return {"deleted": path.name}

    @app.post("/api/replay/start")
    async def start_replay(req: ReplayStartRequest) -> dict:
        ok, msg = runtime.load_replay(req.file, speed=req.speed, loop=req.loop)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg, "status": runtime.status()}

    @app.post("/api/replay/control")
    async def control_replay(req: ReplayControlRequest) -> dict:
        if req.paused is not None:
            runtime.replay_paused = bool(req.paused)
        if req.speed is not None:
            runtime.replay_speed = max(0.25, min(4.0, float(req.speed)))
        if req.seek_index is not None and runtime.replay_records:
            runtime.replay_index = max(0, min(len(runtime.replay_records) - 1, int(req.seek_index)))
        return {"ok": True, "status": runtime.status()}

    @app.post("/api/replay/stop")
    async def stop_replay() -> dict:
        runtime.stop_replay()
        runtime.replay_paused = False
        return {"ok": True, "status": runtime.status()}

    # Pure-RF Guided Labeling & Classifier Training API
    @app.get("/api/training/status")
    async def training_status() -> dict:
        return {
            "model": runtime.pipeline.rf_classifier.summary(),
            "guided": {
                "active": runtime.guided_label is not None,
                "label": runtime.guided_label,
                "remaining_s": max(0.0, round(runtime.guided_end_ts - time.time(), 1))
                if runtime.guided_label
                else 0.0,
                "queue_remaining": len(runtime.guided_queue),
            },
            "valid_labels": list(VALID_LABELS),
        }

    @app.post("/api/training/guided/start")
    async def guided_start(req: GuidedCaptureRequest) -> dict:
        try:
            filename = runtime.start_guided_capture(req.label, duration_s=req.duration_s)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "file": filename, "label": req.label, "duration_s": req.duration_s}

    @app.post("/api/training/guided/sequence")
    async def guided_sequence(req: GuidedSequenceRequest) -> dict:
        try:
            filename = runtime.start_guided_sequence(
                req.labels, duration_s=req.duration_s, notes=req.notes
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "file": filename, "steps": len(req.labels)}

    @app.post("/api/training/train")
    async def train_model(req: TrainRequest) -> dict:
        try:
            summary = await asyncio.to_thread(runtime.train_rf_model, req.bootstrap)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "model": summary}

    # Phase 4: SQLite Longitudinal History API
    @app.get("/api/history/telemetry")
    async def history_telemetry(minutes: int = 15, limit: int = 180) -> dict:
        return {"samples": runtime.history.get_telemetry(minutes=minutes, limit=limit)}

    @app.get("/api/history/events")
    async def history_events(limit: int = 40) -> dict:
        return {"events": runtime.history.get_events(limit=limit)}

    @app.get("/api/history/summary")
    async def history_summary(minutes: int = 60) -> dict:
        return runtime.history.summary(minutes=minutes)

    # Phase 4: Webhook & Home Assistant MQTT Discovery API
    @app.get("/api/integrations/config")
    async def get_integrations_config() -> dict:
        return runtime.integrations.status()

    @app.post("/api/integrations/config")
    async def update_integrations_config(body: dict) -> dict:
        runtime.integrations.save(body)
        return runtime.integrations.status()

    @app.get("/api/integrations/homeassistant")
    async def get_ha_discovery(prefix: str = "ruview/living_room") -> dict:
        return build_home_assistant_discovery(prefix)

    @app.post("/api/integrations/test")
    async def test_webhook() -> dict:
        ok = runtime.integrations.dispatch_event(
            {"kind": "test", "severity": "info", "message": "RuView test webhook", "ts": time.time()},
            force=True,
        )
        return {"dispatched": ok, "status": runtime.integrations.status()}

    # Phase 4: UDP Subnet Allowlist Security API
    @app.get("/api/security/allowlist")
    async def get_allowlist() -> dict:
        return runtime.allowlist.status()

    @app.post("/api/security/allowlist")
    async def set_allowlist(req: AllowlistRequest) -> dict:
        try:
            runtime.allowlist.set_cidrs(req.cidrs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CIDR: {exc}")
        return runtime.allowlist.status()

    @app.get("/api/security/tx-macs")
    async def get_tx_macs() -> dict:
        return runtime.tx_mac_filter.status()

    @app.post("/api/security/tx-macs")
    async def set_tx_macs(req: TXMacFilterRequest) -> dict:
        try:
            runtime.tx_mac_filter.set_macs(req.macs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return runtime.tx_mac_filter.status()

    @app.post("/api/ingest/csv")
    async def ingest_csv(body: Dict[str, str]) -> JSONResponse:
        """Accept a single Espressif CSI_DATA CSV line over HTTP for quick testing."""
        line = body.get("line", "")
        frame = parse_csi_csv_line(line)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid CSI_DATA line")
        if not runtime.tx_mac_filter.check(frame.mac):
            return JSONResponse({"ok": True, "filtered": True, "mac": frame.mac})
        telemetry = runtime.pipeline.process_frame(frame, layout=runtime.layout)
        await runtime._broadcast(telemetry)
        return JSONResponse({"ok": True, "subcarriers": frame.num_subcarriers})

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        runtime.clients.add(ws)
        try:
            if runtime.pipeline.last_telemetry is not None:
                await ws.send_text(json.dumps(runtime._enrich(runtime.pipeline.last_telemetry)))
            while True:
                raw_msg = await ws.receive_text()
                try:
                    msg = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue
                cmd = msg.get("cmd")
                if cmd == "scenario" and isinstance(msg.get("scenario"), str):
                    runtime.simulator.set_scenario(msg["scenario"])
                    if "through_wall" in msg and isinstance(msg["through_wall"], bool):
                        runtime.simulator.through_wall = msg["through_wall"]
                        runtime.layout["wall_enabled"] = msg["through_wall"]
                elif cmd == "mode" and msg.get("mode") in {"sim", "udp", "serial", "replay"}:
                    runtime.mode = msg["mode"]
                elif cmd == "calibrate":
                    runtime.pipeline.start_calibration(num_frames=50)
                elif cmd == "config":
                    if isinstance(msg.get("presence_threshold"), (int, float)):
                        runtime.pipeline.presence_threshold = max(
                            0.05, min(0.95, float(msg["presence_threshold"]))
                        )
                    if isinstance(msg.get("through_wall"), bool):
                        runtime.simulator.through_wall = msg["through_wall"]
                        runtime.layout["wall_enabled"] = msg["through_wall"]
                    if isinstance(msg.get("sim_nodes"), int):
                        runtime.sim_nodes = 1 if msg["sim_nodes"] <= 1 else 3
                    if isinstance(msg.get("agc_enabled"), bool):
                        runtime.pipeline.agc_enabled = msg["agc_enabled"]
                    if isinstance(msg.get("mask_null_subcarriers"), bool):
                        runtime.pipeline.mask_null_subcarriers = msg["mask_null_subcarriers"]
                elif cmd == "layout" and isinstance(msg.get("layout"), dict):
                    runtime.layout = save_layout(LAYOUT_PATH, msg["layout"])
                    runtime.simulator.through_wall = bool(runtime.layout.get("wall_enabled", True))
                elif cmd == "record_start":
                    runtime.start_recording()
                elif cmd == "record_stop":
                    runtime.stop_recording()
                elif cmd == "guided_start" and isinstance(msg.get("label"), str):
                    try:
                        runtime.start_guided_capture(
                            msg["label"],
                            duration_s=float(msg.get("duration_s", 6.0)),
                            notes=str(msg.get("notes", "")),
                        )
                    except ValueError:
                        pass
                elif cmd == "guided_sequence" and isinstance(msg.get("labels"), list):
                    try:
                        runtime.start_guided_sequence(
                            [str(x) for x in msg["labels"]],
                            duration_s=float(msg.get("duration_s", 5.0)),
                            notes=str(msg.get("notes", "")),
                        )
                    except ValueError:
                        pass
                elif cmd == "train_rf":
                    try:
                        await asyncio.to_thread(
                            runtime.train_rf_model, bool(msg.get("bootstrap", True))
                        )
                    except ValueError:
                        pass
                elif cmd == "replay_control":
                    if isinstance(msg.get("paused"), bool):
                        runtime.replay_paused = msg["paused"]
                    if isinstance(msg.get("speed"), (int, float)):
                        runtime.replay_speed = max(0.25, min(4.0, float(msg["speed"])))
                    if isinstance(msg.get("seek_index"), int) and runtime.replay_records:
                        runtime.replay_index = max(
                            0, min(len(runtime.replay_records) - 1, msg["seek_index"])
                        )
                elif cmd == "allowlist" and isinstance(msg.get("cidrs"), list):
                    try:
                        runtime.allowlist.set_cidrs([str(c) for c in msg["cidrs"]])
                    except ValueError:
                        pass
                elif cmd == "tx_macs" and isinstance(msg.get("macs"), list):
                    try:
                        runtime.tx_mac_filter.set_macs([str(m) for m in msg["macs"]])
                    except ValueError:
                        pass
                elif cmd == "replay_start" and isinstance(msg.get("file"), str):
                    runtime.load_replay(
                        msg["file"],
                        speed=float(msg.get("speed", 1.0)),
                        loop=bool(msg.get("loop", True)),
                    )
                elif cmd == "replay_stop":
                    runtime.stop_replay()
                    runtime.replay_paused = False
        except WebSocketDisconnect:
            pass
        finally:
            runtime.clients.discard(ws)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(str(WEB_DIR / "index.html"))

    return app


app = create_app()
