"""Real-time Wi-Fi CSI DSP pipeline: phase sanitization, presence, breathing, and rough pose."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Deque, Dict, List, Optional, Tuple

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

    # Detrend by subtracting a ~3-second moving mean
    win = max(5, int(fs * 3.0))
    detrended: List[float] = []
    running = 0.0
    for i in range(n):
        running += samples[i]
        if i >= win:
            running -= samples[i - win]
        count = min(i + 1, win)
        detrended.append(samples[i] - running / count)

    # Light low-pass smoothing (~0.35s) to suppress motion/noise above 1.5 Hz
    smooth_w = max(1, int(fs * 0.25))
    smoothed: List[float] = []
    for i in range(n):
        lo = max(0, i - smooth_w)
        hi = min(n, i + smooth_w + 1)
        smoothed.append(sum(detrended[lo:hi]) / (hi - lo))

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
    node_id: int
    channel: int = 6
    rssi: int = -55
    noise_floor: int = -92
    packet_count: int = 0
    last_seen: float = 0.0
    subcarriers: int = 0
    mac: str = "00:00:00:00:00:00"
    timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=40))
    link_energy: float = 0.0

    @property
    def rate_hz(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        dt = self.timestamps[-1] - self.timestamps[0]
        return round((len(self.timestamps) - 1) / dt, 1) if dt > 0.05 else 0.0


class CSIPipeline:
    """Stateful real-time DSP pipeline turning raw CSIFrame packets into telemetry snapshots."""

    def __init__(self, history_size: int = 240, presence_threshold: float = 0.30) -> None:
        self.history_size = history_size
        self.presence_threshold = presence_threshold

        self.baseline_amp: Optional[List[float]] = None
        self.baseline_std: Optional[List[float]] = None
        self._calibrating = False
        self._cal_buffer: List[List[float]] = []
        self._cal_target = 60

        self._prev_residual: Optional[List[float]] = None
        self._breath_series: Deque[float] = deque(maxlen=history_size)
        self._breath_times: Deque[float] = deque(maxlen=history_size)
        self._motion_ema = 0.0
        self._presence_ema = 0.0
        self._nodes: Dict[int, NodeStats] = {}
        self.pose_estimator = HeuristicPoseEstimator()
        self.rf_classifier = RFActivityClassifier()
        self.tracker = MultiTargetTracker()
        self.on_event = None  # Optional Callable[[dict], None]

        self._prev_present: Optional[bool] = None
        self._prev_pose: Optional[str] = None
        self.events: Deque[dict] = deque(maxlen=25)
        self.last_telemetry: Optional[dict] = None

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
        self._cal_buffer.clear()
        self._log_event("calibration", f"Baseline calibration started ({self._cal_target} frames)", time.time())

    @property
    def calibration_progress(self) -> float:
        if not self._calibrating:
            return 1.0 if self.baseline_amp is not None else 0.0
        return round(len(self._cal_buffer) / max(1, self._cal_target), 2)

    @property
    def is_calibrating(self) -> bool:
        return self._calibrating

    def _update_calibration(self, amps: List[float], ts: float) -> None:
        if self._cal_buffer and len(amps) != len(self._cal_buffer[0]):
            return
        self._cal_buffer.append(list(amps))
        if len(self._cal_buffer) >= self._cal_target:
            n_sub = len(self._cal_buffer[0])
            count = len(self._cal_buffer)
            means = [sum(row[k] for row in self._cal_buffer) / count for k in range(n_sub)]
            stds = [
                max(
                    0.5,
                    math.sqrt(
                        sum((row[k] - means[k]) ** 2 for row in self._cal_buffer) / count
                    ),
                )
                for k in range(n_sub)
            ]
            self.baseline_amp = means
            self.baseline_std = stds
            self._calibrating = False
            self._cal_buffer.clear()
            self._log_event("calibration", "Empty-room baseline calibrated", ts, "ok")

    def process_frame(
        self,
        frame: CSIFrame,
        hint_pose: Optional[str] = None,
        layout: Optional[dict] = None,
    ) -> dict:
        now = frame.received_at
        amps, raw_phases = frame.amplitudes_and_phases()
        san_phases = sanitize_phase(raw_phases)
        n_sub = len(amps)

        # Track per-node link statistics
        node = self._nodes.get(frame.node_id)
        if node is None:
            node = NodeStats(node_id=frame.node_id)
            self._nodes[frame.node_id] = node
        node.channel = frame.channel
        node.rssi = frame.rssi
        node.noise_floor = frame.noise_floor
        node.packet_count += 1
        node.last_seen = now
        node.subcarriers = n_sub
        node.mac = frame.mac
        node.timestamps.append(now)

        # Auto-seed baseline lazily if never calibrated
        if self.baseline_amp is None or len(self.baseline_amp) != n_sub:
            self.baseline_amp = list(amps)
            self.baseline_std = [1.0] * n_sub

        if self._calibrating:
            self._update_calibration(amps, now)

        baseline = self.baseline_amp
        stds = self.baseline_std or [1.0] * n_sub

        # Residual amplitude & normalized disturbance (z-score magnitude)
        residual = [amps[k] - baseline[k] for k in range(n_sub)]
        z_scores = [abs(residual[k]) / max(0.5, stds[k]) for k in range(n_sub)]
        mean_z = sum(z_scores) / max(1, n_sub)

        # Instantaneous motion energy from frame-to-frame residual delta
        if self._prev_residual is not None and len(self._prev_residual) == n_sub:
            delta_rms = math.sqrt(
                sum((residual[k] - self._prev_residual[k]) ** 2 for k in range(n_sub)) / max(1, n_sub)
            )
        else:
            delta_rms = 0.0
        self._prev_residual = residual

        # Map physical metrics smoothly to [0..1]
        raw_presence = max(0.0, min(1.0, (mean_z - 0.55) / 3.2))
        raw_motion = max(0.0, min(1.0, delta_rms / 5.5))
        node.link_energy = round(0.75 * node.link_energy + 0.25 * raw_presence, 3)

        self._presence_ema = 0.85 * self._presence_ema + 0.15 * raw_presence
        self._motion_ema = 0.80 * self._motion_ema + 0.20 * raw_motion

        # Breathing signal extraction from center subcarriers (most sensitive to chest motion)
        lo = n_sub // 5
        hi = max(lo + 1, (4 * n_sub) // 5)
        breath_sample = sum(residual[lo:hi]) / (hi - lo)
        self._breath_series.append(breath_sample)
        self._breath_times.append(now)

        # Compute BPM roughly on every frame using autocorrelation
        bpm, bpm_conf = estimate_breathing_bpm(
            list(self._breath_series), list(self._breath_times)
        )
        # Normalize latest respiratory wave value for display
        recent_b = list(self._breath_series)[-30:]
        b_mean = sum(recent_b) / len(recent_b)
        b_norm = max(-1.5, min(1.5, (breath_sample - b_mean) * 0.45))

        present = self._presence_ema >= self.presence_threshold or self._motion_ema >= 0.22
        if not present:
            bpm = None
            bpm_conf = 0.0

        # Multi-node weighted link localization when >=2 active nodes exist
        link_energies = {
            nd.node_id: nd.link_energy for nd in self._nodes.values() if (now - nd.last_seen) < 5.0
        }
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

        # Pure-RF feature vector & optional trained classifier prediction
        rf_features = extract_rf_features(
            residual=residual,
            san_phase=san_phases,
            delta_rms=delta_rms,
            recent_breath_series=list(self._breath_series),
            rssi=frame.rssi,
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
            presence_score=self._presence_ema,
            motion_index=self._motion_ema,
            breath_wave=b_norm,
            subcarrier_profile=[abs(r) for r in residual],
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
                self._log_event("pose", f"Activity changed: {self._prev_pose} → {pose}", now, "info")
        self._prev_pose = pose

        alert = None
        if present and pose == "lying":
            alert = {"kind": "possible_fall", "message": "Lying posture detected — verify safety"}

        # Node summary
        nodes_out = []
        for nd in sorted(self._nodes.values(), key=lambda x: x.node_id):
            age = round(now - nd.last_seen, 2)
            nodes_out.append(
                {
                    "node_id": nd.node_id,
                    "mac": nd.mac,
                    "channel": nd.channel,
                    "rssi": nd.rssi,
                    "noise_floor": nd.noise_floor,
                    "rate_hz": nd.rate_hz,
                    "subcarriers": nd.subcarriers,
                    "packets": nd.packet_count,
                    "link_energy": nd.link_energy,
                    "age_s": age,
                    "online": age < 5.0,
                }
            )

        telemetry = {
            "ts": round(now, 3),
            "node_id": frame.node_id,
            "channel": frame.channel,
            "rssi": frame.rssi,
            "noise_floor": frame.noise_floor,
            "subcarriers": n_sub,
            "present": present,
            "presence_score": round(self._presence_ema, 3),
            "presence_threshold": self.presence_threshold,
            "motion_index": round(self._motion_ema, 3),
            "breathing_bpm": bpm,
            "breathing_conf": bpm_conf,
            "breathing_wave": round(b_norm, 3),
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
            "amplitude": [round(a, 2) for a in amps],
            "baseline": [round(b, 2) for b in baseline],
            "residual": [round(r, 2) for r in residual],
            "phase": [round(p, 3) for p in san_phases],
            "calibrating": self._calibrating,
            "cal_progress": self.calibration_progress,
            "alert": alert,
            "events": list(self.events)[:10],
            "nodes": nodes_out,
        }
        self.last_telemetry = telemetry
        return telemetry
