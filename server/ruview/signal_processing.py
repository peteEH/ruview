"""Real-time Wi-Fi CSI DSP pipeline: phase sanitization, presence, breathing, and rough pose."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Deque, Dict, List, Optional, Tuple

from .dsp_filters import (
    ButterworthBandpass,
    compute_doppler_spectrum,
    hampel_filter_last,
    normalize_agc,
    valid_subcarrier_mask,
)
from .multi_target import MultiTargetTracker
from .protocol import CSIFrame
from .rf_classifier import RFActivityClassifier, extract_rf_features
from .room_layout import compute_zone_heatmap, estimate_position_from_links

# Standard COCO-17 keypoint indices for frontend skeleton rendering
COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def unwrap_phase(phases: List[float]) -> List[float]:
    """Unwrap phase array (radians) to remove 2*pi discontinuities."""
    if not phases:
        return []
    out = [phases[0]]
    offset = 0.0
    for i in range(1, len(phases)):
        diff = phases[i] - phases[i - 1]
        if diff > math.pi:
            offset -= 2.0 * math.pi
        elif diff < -math.pi:
            offset += 2.0 * math.pi
        out.append(phases[i] + offset)
    return out


def sanitize_phase(phases: List[float]) -> List[float]:
    """Remove CFO/SFO linear phase slope and constant phase offset across subcarriers.

    Implements the standard linear transform:
        phi_hat[k] = phi[k] - (a * k + b)
    where a and b are the least-squares slope and intercept across valid subcarriers.
    """
    n = len(phases)
    if n < 3:
        return list(phases)

    unwrapped = unwrap_phase(phases)
    mean_k = (n - 1) / 2.0
    mean_p = sum(unwrapped) / n

    num = 0.0
    den = 0.0
    for k, p in enumerate(unwrapped):
        dk = k - mean_k
        num += dk * (p - mean_p)
        den += dk * dk

    slope = num / den if den > 1e-12 else 0.0
    intercept = mean_p - slope * mean_k
    return [unwrapped[k] - (slope * k + intercept) for k in range(n)]


def estimate_breathing_bpm(
    samples: List[float], timestamps: List[float], min_bpm: float = 6.0, max_bpm: float = 32.0
) -> Tuple[Optional[float], float]:
    """Estimate breathing rate (BPM) and confidence [0, 1] from a detrended CSI time series.

    Uses normalized autocorrelation over lags corresponding to 6–32 BPM (0.1–0.53 Hz).
    """
    n = len(samples)
    if n < 40 or len(timestamps) != n:
        return None, 0.0

    duration = timestamps[-1] - timestamps[0]
    if duration < 4.0:
        return None, 0.0

    fs = (n - 1) / duration
    if fs < 4.0:
        return None, 0.0

    # Subtract mean and run 4th-order Butterworth bandpass over [0.10, 0.55] Hz (6-33 BPM)
    mean_v = sum(samples) / n
    centered = [x - mean_v for x in samples]
    bp = ButterworthBandpass(fs=fs, low_hz=max(0.08, min_bpm / 60.0), high_hz=min(0.60, max_bpm / 60.0))
    smoothed = bp.filter_series(centered)
    # Trim first ~1s transient if we have enough length
    trim = min(int(fs * 0.8), len(smoothed) // 6)
    if len(smoothed) - trim >= 32:
        smoothed = smoothed[trim:]
    n = len(smoothed)

    energy = sum(v * v for v in smoothed)
    if energy < 1e-6:
        return None, 0.0

    min_lag = max(2, int(fs * 60.0 / max_bpm))
    max_lag = min(n // 2, int(fs * 60.0 / min_bpm))
    if max_lag <= min_lag + 2:
        return None, 0.0

    best_lag = -1
    best_corr = -1.0
    for lag in range(min_lag, max_lag + 1):
        dot = 0.0
        e1 = 0.0
        e2 = 0.0
        limit = n - lag
        for i in range(limit):
            a = smoothed[i]
            b = smoothed[i + lag]
            dot += a * b
            e1 += a * a
            e2 += b * b
        denom = math.sqrt(e1 * e2)
        corr = dot / denom if denom > 1e-9 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    if best_lag <= 0 or best_corr < 0.25:
        return None, max(0.0, best_corr)

    bpm = 60.0 * fs / best_lag
    conf = max(0.0, min(1.0, (best_corr - 0.15) / 0.75))
    return round(bpm, 1), round(conf, 2)


def _make_skeleton(
    cx: float,
    cy: float,
    scale: float,
    pose: str,
    phase: float,
    breath: float,
    conf: float,
) -> List[Dict[str, float]]:
    """Generate a normalized 17-keypoint COCO skeleton in room coordinates [0..1]."""
    b = 0.008 * breath
    # Base standing offsets relative to hip-center (cx, cy)
    pts: Dict[str, Tuple[float, float]] = {
        "nose": (0.0, -0.34 + b),
        "left_eye": (-0.018, -0.36 + b),
        "right_eye": (0.018, -0.36 + b),
        "left_ear": (-0.036, -0.34 + b),
        "right_ear": (0.036, -0.34 + b),
        "left_shoulder": (-0.095, -0.22 + b),
        "right_shoulder": (0.095, -0.22 + b),
        "left_elbow": (-0.13, -0.09 + b * 0.5),
        "right_elbow": (0.13, -0.09 + b * 0.5),
        "left_wrist": (-0.14, 0.04),
        "right_wrist": (0.14, 0.04),
        "left_hip": (-0.055, 0.02),
        "right_hip": (0.055, 0.02),
        "left_knee": (-0.06, 0.20),
        "right_knee": (0.06, 0.20),
        "left_ankle": (-0.065, 0.37),
        "right_ankle": (0.065, 0.37),
    }

    if pose == "sitting":
        pts["nose"] = (0.0, -0.25 + b)
        pts["left_eye"] = (-0.018, -0.27 + b)
        pts["right_eye"] = (0.018, -0.27 + b)
        pts["left_ear"] = (-0.036, -0.25 + b)
        pts["right_ear"] = (0.036, -0.25 + b)
        pts["left_shoulder"] = (-0.095, -0.14 + b)
        pts["right_shoulder"] = (0.095, -0.14 + b)
        pts["left_elbow"] = (-0.12, -0.02 + b * 0.4)
        pts["right_elbow"] = (0.12, -0.02 + b * 0.4)
        pts["left_wrist"] = (-0.07, 0.07)
        pts["right_wrist"] = (0.07, 0.07)
        pts["left_hip"] = (-0.055, 0.09)
        pts["right_hip"] = (0.055, 0.09)
        pts["left_knee"] = (-0.11, 0.14)
        pts["right_knee"] = (0.11, 0.14)
        pts["left_ankle"] = (-0.12, 0.30)
        pts["right_ankle"] = (0.12, 0.30)
    elif pose == "walking":
        stride = math.sin(phase * 3.8)
        arm = -stride
        pts["left_elbow"] = (-0.12, -0.08 + 0.04 * arm)
        pts["right_elbow"] = (0.12, -0.08 - 0.04 * arm)
        pts["left_wrist"] = (-0.13 + 0.05 * arm, 0.04 - 0.06 * abs(arm))
        pts["right_wrist"] = (0.13 - 0.05 * arm, 0.04 - 0.06 * abs(arm))
        pts["left_knee"] = (-0.06 + 0.07 * stride, 0.20 - 0.02 * abs(stride))
        pts["right_knee"] = (0.06 - 0.07 * stride, 0.20 - 0.02 * abs(stride))
        pts["left_ankle"] = (-0.065 + 0.11 * stride, 0.37 - 0.03 * max(0.0, stride))
        pts["right_ankle"] = (0.065 - 0.11 * stride, 0.37 - 0.03 * max(0.0, -stride))
    elif pose == "waving":
        wave = math.sin(phase * 5.2)
        pts["right_elbow"] = (0.18, -0.25 + b)
        pts["right_wrist"] = (0.24 + 0.07 * wave, -0.39 + 0.03 * math.cos(phase * 5.2))
        pts["left_elbow"] = (-0.12, -0.09 + b * 0.5)
        pts["left_wrist"] = (-0.13, 0.04)
    elif pose == "lying":
        # Rotate horizontally for fall / lying down posture
        rotated: Dict[str, Tuple[float, float]] = {}
        for k, (px, py) in pts.items():
            rotated[k] = (-py * 0.92, px * 0.62 + 0.18 + b * 0.5)
        pts = rotated

    keypoints: List[Dict[str, float]] = []
    for name in COCO_KEYPOINTS:
        px, py = pts[name]
        keypoints.append(
            {
                "name": name,
                "x": round(max(0.05, min(0.95, cx + px * scale)), 4),
                "y": round(max(0.05, min(0.95, cy + py * scale)), 4),
                "c": round(conf, 2),
            }
        )
    return keypoints


class HeuristicPoseEstimator:
    """Baseline heuristic pose estimator driven by CSI energy, variance, and phase dynamics.

    Structured behind a clean interface so a trained PyTorch/ONNX model (e.g. WiFlow / DensePose)
    can be dropped in later without changing the server or Web UI.
    """

    source_name = "heuristic"

    def __init__(self) -> None:
        self._anim_t = time.monotonic()
        self._cx = 0.50
        self._cy = 0.52

    def estimate(
        self,
        present: bool,
        presence_score: float,
        motion_index: float,
        breath_wave: float,
        subcarrier_profile: List[float],
        hint_pose: Optional[str] = None,
        target_pos: Optional[Tuple[float, float]] = None,
    ) -> Tuple[str, float, List[Dict[str, float]]]:
        now = time.monotonic()
        dt = max(0.0, min(0.2, now - self._anim_t))
        self._anim_t = now

        if not present:
            return "empty", 0.0, []

        # If simulator provides ground-truth scenario label, still compute smoothly from DSP
        if hint_pose in {"standing", "sitting", "walking", "waving", "lying", "breathing"}:
            pose = "standing" if hint_pose == "breathing" else hint_pose
        else:
            if motion_index > 0.62:
                pose = "walking"
            elif motion_index > 0.34:
                pose = "waving"
            elif presence_score > 0.72 and motion_index < 0.14:
                pose = "sitting"
            else:
                pose = "standing"

        # Subtle center-of-mass drift from low/high subcarrier energy imbalance
        if target_pos is not None:
            target_cx, target_cy = target_pos
        else:
            if subcarrier_profile:
                mid = len(subcarrier_profile) // 2
                left_e = sum(subcarrier_profile[:mid]) / max(1, mid)
                right_e = sum(subcarrier_profile[mid:]) / max(1, len(subcarrier_profile) - mid)
                imbalance = max(-0.18, min(0.18, (right_e - left_e) * 0.05))
            else:
                imbalance = 0.0

            target_cx = 0.56 + imbalance * 0.8
            if pose == "walking":
                target_cx = 0.56 + 0.13 * math.sin(now * 0.9)
            target_cy = 0.56 if pose == "sitting" else (0.58 if pose == "lying" else 0.50)

        alpha = min(1.0, dt * 3.5)
        self._cx += (target_cx - self._cx) * alpha
        self._cy += (target_cy - self._cy) * alpha

        conf = max(0.35, min(0.92, 0.45 + 0.45 * presence_score))
        skeleton = _make_skeleton(
            cx=self._cx,
            cy=self._cy,
            scale=0.88,
            pose=pose,
            phase=now,
            breath=breath_wave,
            conf=conf,
        )
        return pose, round(conf, 2), skeleton


@dataclass
class NodeStats:
    """Isolated per-node link telemetry, diagnostics, and DSP state."""

    node_id: int
    history_size: int = 240
    channel: int = 6
    rssi: int = -55
    noise_floor: int = -92
    packet_count: int = 0
    last_seen: float = 0.0
    subcarriers: int = 0
    active_subcarriers: int = 0
    mac: str = "00:00:00:00:00:00"
    timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=40))

    # Per-node real-hardware diagnostics
    last_seq: Optional[int] = None
    seq_gaps: int = 0
    expected_subcarriers: Optional[int] = None
    iq_mismatches: int = 0
    agc_scale: float = 1.0
    agc_jumps: int = 0
    jitter_ms: float = 0.0
    _prev_dt: Optional[float] = None

    # Per-node isolated DSP buffers
    baseline_amp: Optional[List[float]] = None
    baseline_std: Optional[List[float]] = None
    calibrating: bool = False
    cal_target: int = 50
    cal_buffer: List[List[float]] = field(default_factory=list)
    prev_residual: Optional[List[float]] = None
    raw_breath_series: Deque[float] = field(default_factory=lambda: deque(maxlen=240))
    breath_series: Deque[float] = field(default_factory=lambda: deque(maxlen=240))
    breath_times: Deque[float] = field(default_factory=lambda: deque(maxlen=240))

    presence_ema: float = 0.0
    motion_ema: float = 0.0
    link_energy: float = 0.0
    breathing_bpm: Optional[float] = None
    breathing_conf: float = 0.0
    doppler_spectrum: List[float] = field(default_factory=lambda: [0.0] * 16)
    dominant_hz: float = 0.0

    @property
    def rate_hz(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        dt = self.timestamps[-1] - self.timestamps[0]
        return round((len(self.timestamps) - 1) / dt, 1) if dt > 0.05 else 0.0

    @property
    def loss_pct(self) -> float:
        total = self.packet_count + self.seq_gaps
        if total <= 0:
            return 0.0
        return round((self.seq_gaps / total) * 100.0, 1)

    def reset_calibration(self, num_frames: int) -> None:
        self.calibrating = True
        self.cal_target = max(10, num_frames)
        self.cal_buffer.clear()

    def update_calibration(self, amps: List[float]) -> bool:
        """Append frame to calibration buffer. Returns True when calibration completes."""
        if self.cal_buffer and len(amps) != len(self.cal_buffer[0]):
            return False
        self.cal_buffer.append(list(amps))
        if len(self.cal_buffer) >= self.cal_target:
            n_sub = len(self.cal_buffer[0])
            count = len(self.cal_buffer)
            means = [sum(row[k] for row in self.cal_buffer) / count for k in range(n_sub)]
            stds = [
                max(
                    0.5,
                    math.sqrt(sum((row[k] - means[k]) ** 2 for row in self.cal_buffer) / count),
                )
                for k in range(n_sub)
            ]
            self.baseline_amp = means
            self.baseline_std = stds
            self.calibrating = False
            self.cal_buffer.clear()
            return True
        return False


class CSIPipeline:
    """Real-time multi-node Wi-Fi CSI DSP pipeline with per-node state isolation and fusion."""

    def __init__(
        self,
        history_size: int = 240,
        presence_threshold: float = 0.30,
        agc_enabled: bool = True,
        mask_null_subcarriers: bool = True,
    ) -> None:
        self.history_size = history_size
        self.presence_threshold = presence_threshold
        self.agc_enabled = agc_enabled
        self.mask_null_subcarriers = mask_null_subcarriers

        self._calibrating = False
        self._cal_target = 50
        self._nodes: Dict[int, NodeStats] = {}
        self.pose_estimator = HeuristicPoseEstimator()
        self.rf_classifier = RFActivityClassifier()
        self.tracker = MultiTargetTracker()
        self.on_event = None  # Optional Callable[[dict], None]

        self._prev_present: Optional[bool] = None
        self._prev_pose: Optional[str] = None
        self.events: Deque[dict] = deque(maxlen=25)
        self.last_telemetry: Optional[dict] = None

    @property
    def baseline_amp(self) -> Optional[List[float]]:
        primary = self._nodes.get(1) or (next(iter(self._nodes.values()), None))
        return primary.baseline_amp if primary else None

    @property
    def baseline_std(self) -> Optional[List[float]]:
        primary = self._nodes.get(1) or (next(iter(self._nodes.values()), None))
        return primary.baseline_std if primary else None

    def _log_event(self, kind: str, message: str, ts: float, severity: str = "info") -> None:
        ev = {
            "ts": round(ts, 1),
            "time_str": time.strftime("%H:%M:%S", time.localtime(ts)),
            "kind": kind,
            "message": message,
            "severity": severity,
        }
        self.events.appendleft(ev)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def start_calibration(self, num_frames: int = 50) -> None:
        self._calibrating = True
        self._cal_target = max(10, num_frames)
        for nd in self._nodes.values():
            nd.reset_calibration(self._cal_target)
        self._log_event(
            "calibration",
            f"Per-node baseline calibration started ({self._cal_target} frames/node)",
            time.time(),
        )

    @property
    def calibration_progress(self) -> float:
        if not self._calibrating:
            return 1.0 if any(nd.baseline_amp is not None for nd in self._nodes.values()) else 0.0
        if not self._nodes:
            return 0.0
        progs = [
            1.0 if not nd.calibrating else len(nd.cal_buffer) / max(1, nd.cal_target)
            for nd in self._nodes.values()
        ]
        return round(sum(progs) / len(progs), 2)

    @property
    def is_calibrating(self) -> bool:
        return self._calibrating

    def process_frame(
        self,
        frame: CSIFrame,
        hint_pose: Optional[str] = None,
        layout: Optional[dict] = None,
    ) -> dict:
        now = frame.received_at
        raw_amps, raw_phases = frame.amplitudes_and_phases()
        san_phases = sanitize_phase(raw_phases)
        n_sub = len(raw_amps)

        # Look up or create isolated per-node DSP state
        node = self._nodes.get(frame.node_id)
        if node is None:
            node = NodeStats(node_id=frame.node_id, history_size=self.history_size)
            node.raw_breath_series = deque(maxlen=self.history_size)
            node.breath_series = deque(maxlen=self.history_size)
            node.breath_times = deque(maxlen=self.history_size)
            if self._calibrating:
                node.reset_calibration(self._cal_target)
            self._nodes[frame.node_id] = node

        # Track packet timing jitter & sequence gaps
        if node.timestamps:
            dt = max(0.0, now - node.timestamps[-1])
            if node._prev_dt is not None:
                diff_ms = abs(dt - node._prev_dt) * 1000.0
                node.jitter_ms = round(0.8 * node.jitter_ms + 0.2 * diff_ms, 1)
            node._prev_dt = dt
        if node.last_seq is not None and frame.seq > node.last_seq + 1:
            gap = frame.seq - node.last_seq - 1
            if gap < 500:  # ignore wraparound / reboot jumps
                node.seq_gaps += gap
        node.last_seq = frame.seq

        # Detect subcarrier count changes (e.g. mixed 11b/g and 11n frames)
        if node.expected_subcarriers is None:
            node.expected_subcarriers = n_sub
        elif n_sub != node.expected_subcarriers:
            node.iq_mismatches += 1
            node.expected_subcarriers = n_sub
            node.baseline_amp = None
            node.prev_residual = None

        node.channel = frame.channel
        node.rssi = frame.rssi
        node.noise_floor = frame.noise_floor
        node.packet_count += 1
        node.last_seen = now
        node.subcarriers = n_sub
        node.mac = frame.mac
        node.timestamps.append(now)

        # Optional per-packet AGC normalization
        if self.agc_enabled:
            proc_amps, scale = normalize_agc(raw_amps, target_mean=20.0)
            if node.packet_count > 2 and abs(scale - node.agc_scale) / max(0.05, node.agc_scale) > 0.30:
                node.agc_jumps += 1
            node.agc_scale = scale
        else:
            proc_amps = list(raw_amps)
            node.agc_scale = 1.0

        # Active subcarrier mask (drops outer guard & DC bins on DSP math)
        active_idx = valid_subcarrier_mask(n_sub) if self.mask_null_subcarriers else list(range(n_sub))
        node.active_subcarriers = len(active_idx)

        # Per-node baseline seeding & calibration
        if node.baseline_amp is None or len(node.baseline_amp) != n_sub:
            node.baseline_amp = list(proc_amps)
            node.baseline_std = [1.0] * n_sub

        if node.calibrating:
            done = node.update_calibration(proc_amps)
            if done:
                all_done = all(not nd.calibrating for nd in self._nodes.values())
                if all_done and self._calibrating:
                    self._calibrating = False
                    self._log_event(
                        "calibration",
                        f"Baseline calibrated across {len(self._nodes)} node(s)",
                        now,
                        "ok",
                    )

        baseline = node.baseline_amp
        stds = node.baseline_std or [1.0] * n_sub

        # Residual computed strictly against THIS node's own baseline
        residual = [proc_amps[k] - baseline[k] for k in range(n_sub)]
        z_scores = [abs(residual[k]) / max(0.5, stds[k]) for k in active_idx]
        mean_z = sum(z_scores) / max(1, len(z_scores))

        # Per-node frame-to-frame residual delta (never compares different RX nodes!)
        if node.prev_residual is not None and len(node.prev_residual) == n_sub:
            delta_rms = math.sqrt(
                sum((residual[k] - node.prev_residual[k]) ** 2 for k in active_idx)
                / max(1, len(active_idx))
            )
        else:
            delta_rms = 0.0
        node.prev_residual = residual

        # Map physical metrics smoothly to [0..1] using per-node calibrated noise-floor deadbands
        noise_rms = math.sqrt(sum(stds[k] * stds[k] for k in active_idx) / max(1, len(active_idx)))
        motion_floor = min(1.6, 0.95 * noise_rms)
        z_scale = 2.4 if self.agc_enabled else 3.2
        m_scale = 4.2 if self.agc_enabled else 5.5
        raw_presence = max(0.0, min(1.0, (mean_z - 0.55) / z_scale))
        raw_motion = max(0.0, min(1.0, (delta_rms - motion_floor) / m_scale))

        node.link_energy = round(0.75 * node.link_energy + 0.25 * raw_presence, 3)
        node.presence_ema = 0.82 * node.presence_ema + 0.18 * raw_presence
        node.motion_ema = 0.78 * node.motion_ema + 0.22 * raw_motion

        # Per-node breathing signal extraction from active center subcarriers + Hampel outlier filter
        if active_idx:
            c_lo = len(active_idx) // 5
            c_hi = max(c_lo + 1, (4 * len(active_idx)) // 5)
            breath_idx = active_idx[c_lo:c_hi]
        else:
            breath_idx = list(range(n_sub))
        raw_b = sum(residual[k] for k in breath_idx) / max(1, len(breath_idx))
        node.raw_breath_series.append(raw_b)
        cleaned_b = hampel_filter_last(list(node.raw_breath_series), window=7, n_sigma=3.0)
        node.breath_series.append(cleaned_b)
        node.breath_times.append(now)

        # Butterworth bandpass autocorrelation breathing BPM & DFT Doppler spectrum per node
        n_bpm, n_conf = estimate_breathing_bpm(list(node.breath_series), list(node.breath_times))
        node.breathing_bpm = n_bpm
        node.breathing_conf = n_conf
        node.doppler_spectrum, node.dominant_hz = compute_doppler_spectrum(
            list(node.breath_series), list(node.breath_times), n_bins=16, max_hz=5.0
        )

        # Multi-node fusion across online nodes (< 5s age)
        online_nodes = [nd for nd in self._nodes.values() if (now - nd.last_seen) < 5.0]
        if not online_nodes:
            online_nodes = [node]

        fused_presence = max(nd.presence_ema for nd in online_nodes)
        fused_motion = max(nd.motion_ema for nd in online_nodes)
        present = fused_presence >= self.presence_threshold or fused_motion >= 0.22

        # Pick highest-confidence respiratory estimate across online nodes
        best_breath_node = max(online_nodes, key=lambda nd: nd.breathing_conf)
        bpm = best_breath_node.breathing_bpm if present else None
        bpm_conf = best_breath_node.breathing_conf if present else 0.0

        # Normalize latest respiratory wave value for display
        recent_b = list(node.breath_series)[-30:]
        b_mean = sum(recent_b) / len(recent_b)
        b_norm = max(-1.5, min(1.5, (cleaned_b - b_mean) * 0.55))

        # Multi-node weighted link localization when >=2 active nodes exist
        link_energies = {nd.node_id: nd.link_energy for nd in online_nodes}
        fused_pos = None
        if layout is not None and len(link_energies) >= 2 and present:
            fused_pos = estimate_position_from_links(layout, link_energies)

        # 2D RF Fresnel zone-occupancy heatmap & multi-target peak tracking
        heatmap = None
        active_zone = "Clear"
        if layout is not None:
            heatmap, active_zone = compute_zone_heatmap(
                layout, link_energies, subject_pos=fused_pos if present else None
            )
        targets = self.tracker.update(
            heatmap=heatmap,
            present=present,
            ts=now,
            primary_pos=fused_pos,
        )

        # Pure-RF feature vector with real DFT Doppler band energies
        rf_features = extract_rf_features(
            residual=[residual[k] for k in active_idx],
            san_phase=[san_phases[k] for k in active_idx],
            delta_rms=delta_rms,
            recent_breath_series=list(node.breath_series),
            rssi=frame.rssi,
            recent_timestamps=list(node.breath_times),
        )
        rf_probs: Dict[str, float] = {}
        pose_source = self.pose_estimator.source_name
        effective_hint = hint_pose
        if hint_pose is None and self.rf_classifier.trained and present:
            pred_label, pred_conf, rf_probs = self.rf_classifier.predict(rf_features)
            if pred_label in {"standing", "breathing", "sitting", "walking", "waving", "lying"}:
                effective_hint = pred_label
                pose_source = "rf-classifier"
        elif self.rf_classifier.trained:
            _, _, rf_probs = self.rf_classifier.predict(rf_features)

        pose, pose_conf, keypoints = self.pose_estimator.estimate(
            present=present,
            presence_score=fused_presence,
            motion_index=fused_motion,
            breath_wave=b_norm,
            subcarrier_profile=[abs(residual[k]) for k in active_idx],
            hint_pose=effective_hint,
            target_pos=fused_pos,
        )

        # Track semantic state transitions in event timeline
        if self._prev_present is not None and present != self._prev_present:
            if present:
                self._log_event("presence", "Human presence detected", now, "ok")
            else:
                self._log_event("presence", "Room cleared", now, "info")
        self._prev_present = present

        if self._prev_pose is not None and pose != self._prev_pose and pose != "empty":
            if pose == "lying":
                self._log_event("fall", "Pose changed to LYING — possible fall", now, "alert")
            else:
                self._log_event(
                    "pose", f"Activity changed: {self._prev_pose} → {pose}", now, "info"
                )
        self._prev_pose = pose

        alert = None
        if present and pose == "lying":
            alert = {"kind": "possible_fall", "message": "Lying posture detected — verify safety"}

        # Node summary & aggregate real-hardware diagnostics
        nodes_out = []
        total_gaps = 0
        total_mismatches = 0
        total_agc_jumps = 0
        max_jitter = 0.0
        for nd in sorted(self._nodes.values(), key=lambda x: x.node_id):
            age = round(now - nd.last_seen, 2)
            total_gaps += nd.seq_gaps
            total_mismatches += nd.iq_mismatches
            total_agc_jumps += nd.agc_jumps
            max_jitter = max(max_jitter, nd.jitter_ms)
            nodes_out.append(
                {
                    "node_id": nd.node_id,
                    "mac": nd.mac,
                    "channel": nd.channel,
                    "rssi": nd.rssi,
                    "noise_floor": nd.noise_floor,
                    "rate_hz": nd.rate_hz,
                    "subcarriers": nd.subcarriers,
                    "active_subcarriers": nd.active_subcarriers,
                    "packets": nd.packet_count,
                    "seq_gaps": nd.seq_gaps,
                    "loss_pct": nd.loss_pct,
                    "jitter_ms": nd.jitter_ms,
                    "iq_mismatches": nd.iq_mismatches,
                    "agc_scale": nd.agc_scale,
                    "agc_jumps": nd.agc_jumps,
                    "link_energy": nd.link_energy,
                    "age_s": age,
                    "online": age < 5.0,
                }
            )

        diagnostics = {
            "agc_enabled": self.agc_enabled,
            "mask_null_subcarriers": self.mask_null_subcarriers,
            "seq_gaps": total_gaps,
            "iq_mismatches": total_mismatches,
            "agc_jumps": total_agc_jumps,
            "max_jitter_ms": round(max_jitter, 1),
            "dominant_hz": node.dominant_hz,
        }

        telemetry = {
            "ts": round(now, 3),
            "node_id": frame.node_id,
            "channel": frame.channel,
            "rssi": frame.rssi,
            "noise_floor": frame.noise_floor,
            "subcarriers": n_sub,
            "active_subcarriers": len(active_idx),
            "present": present,
            "presence_score": round(fused_presence, 3),
            "presence_threshold": self.presence_threshold,
            "motion_index": round(fused_motion, 3),
            "breathing_bpm": bpm,
            "breathing_conf": bpm_conf,
            "breathing_wave": round(b_norm, 3),
            "doppler_spectrum": node.doppler_spectrum,
            "dominant_hz": node.dominant_hz,
            "pose": pose,
            "pose_conf": pose_conf,
            "pose_source": pose_source,
            "keypoints": keypoints,
            "fused_pos": {"x": fused_pos[0], "y": fused_pos[1]} if fused_pos else None,
            "targets": targets,
            "active_zone": active_zone,
            "heatmap": heatmap,
            "rf_features": rf_features,
            "rf_probs": rf_probs,
            "rf_model_trained": self.rf_classifier.trained,
            "link_energies": link_energies,
            "amplitude": [round(a, 2) for a in proc_amps],
            "baseline": [round(b, 2) for b in baseline],
            "residual": [round(r, 2) for r in residual],
            "phase": [round(p, 3) for p in san_phases],
            "calibrating": self._calibrating,
            "cal_progress": self.calibration_progress,
            "diagnostics": diagnostics,
            "alert": alert,
            "events": list(self.events)[:10],
            "nodes": nodes_out,
        }
        self.last_telemetry = telemetry
        return telemetry

