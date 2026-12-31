"""Physics-inspired synthetic ESP32-S3/C3 CSI generator for testing without hardware."""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List

from .protocol import CSIFrame

SCENARIOS: Dict[str, str] = {
    "empty": "Empty room (baseline noise floor)",
    "breathing": "Stationary person breathing (16 BPM)",
    "standing": "Standing still with subtle posture sway",
    "sitting": "Seated person with calm breathing (14 BPM)",
    "walking": "Person walking through-wall across Fresnel zone",
    "waving": "Arm waving gesture near RX node",
    "lying": "Person lying down / post-fall state (12 BPM)",
}


class CSISimulator:
    """Generates realistic 56-subcarrier OFDM CSI frames modeling multipath & human motion."""

    def __init__(self, num_subcarriers: int = 56, seed: int = 42) -> None:
        self.num_subcarriers = num_subcarriers
        self.scenario = "walking"
        self.through_wall = True
        self.sample_rate_hz = 20.0
        self._rng = random.Random(seed)
        self._node_seq: Dict[int, int] = {}
        self._start = time.monotonic()
        self._override_origin: float | None = None

        # Static room multipath channel profile H0(f_k)
        self._base_amp = [
            22.0
            + 6.5 * math.sin(2.0 * math.pi * k / 18.0 + 0.4)
            + 3.2 * math.cos(2.0 * math.pi * k / 9.0)
            for k in range(num_subcarriers)
        ]
        self._base_phase = [
            0.18 * k - 1.1 + 0.35 * math.sin(2.0 * math.pi * k / 14.0)
            for k in range(num_subcarriers)
        ]

    def set_scenario(self, name: str) -> bool:
        if name not in SCENARIOS:
            return False
        self.scenario = name
        return True

    def next_frame(
        self,
        node_id: int = 1,
        ts_override: float | None = None,
        node_gain: float = 1.0,
    ) -> CSIFrame:
        seq = self._node_seq.get(node_id, 0) + 1
        self._node_seq[node_id] = seq
        if ts_override is not None:
            if self._override_origin is None:
                self._override_origin = ts_override
            t = ts_override - self._override_origin
            now = ts_override
        else:
            t = time.monotonic() - self._start
            now = time.time()

        wall_atten = 0.80 if self.through_wall else 1.0
        noise_std = 0.45 if self.through_wall else 0.32
        rssi_base = -58 if self.through_wall else -44

        # Dynamic perturbation parameters per scenario
        breath_hz = 16.0 / 60.0  # 0.267 Hz
        breath_amp = 0.0
        motion_amp = 0.0
        motion_freq = 0.0
        static_shift = 0.0
        rssi_mod = 0.0

        sc = self.scenario
        if sc == "empty":
            breath_amp = 0.0
            motion_amp = 0.0
            static_shift = 0.0
        elif sc == "breathing":
            breath_hz = 16.0 / 60.0
            breath_amp = 2.4
            static_shift = 3.2
        elif sc == "standing":
            breath_hz = 17.0 / 60.0
            breath_amp = 2.0
            motion_amp = 1.4
            motion_freq = 0.85
            static_shift = 4.6
        elif sc == "sitting":
            breath_hz = 14.0 / 60.0
            breath_amp = 2.2
            motion_amp = 0.6
            motion_freq = 0.45
            static_shift = 5.4
        elif sc == "walking":
            breath_hz = 20.0 / 60.0
            breath_amp = 1.6
            motion_amp = 9.2
            motion_freq = 1.65
            static_shift = 6.2
            rssi_mod = 4.5 * math.sin(2.0 * math.pi * 0.45 * t)
        elif sc == "waving":
            breath_hz = 18.0 / 60.0
            breath_amp = 1.8
            motion_amp = 5.6
            motion_freq = 2.35
            static_shift = 4.2
            rssi_mod = 2.0 * math.sin(2.0 * math.pi * 1.4 * t)
        elif sc == "lying":
            breath_hz = 12.0 / 60.0
            breath_amp = 2.5
            motion_amp = 0.35
            motion_freq = 0.30
            static_shift = 4.8

        # Realistic carrier frequency / sampling timing offset (to exercise phase sanitization)
        cfo_slope = 0.04 * math.sin(t * 0.7)
        cfo_offset = 0.8 * math.cos(t * 0.5)

        iq: List[int] = []
        breath_sig = math.sin(2.0 * math.pi * breath_hz * t)
        for k in range(self.num_subcarriers):
            spatial_weight = 0.55 + 0.45 * math.sin(2.0 * math.pi * k / 22.0 + 0.2)
            # Slightly stronger energy on upper subcarriers when moving
            side_bias = 1.0 + (0.28 if sc == "walking" else 0.12) * math.sin(t * 0.9) * (
                (k / self.num_subcarriers) - 0.5
            )
            body_mod = node_gain * (
                static_shift * spatial_weight
                + breath_amp * spatial_weight * breath_sig
                + motion_amp
                * math.sin(2.0 * math.pi * motion_freq * t + k * 0.22)
                * side_bias
            )
            amp = max(
                2.0,
                self._base_amp[k] * wall_atten
                + body_mod
                + self._rng.gauss(0.0, noise_std),
            )
            phase = (
                self._base_phase[k]
                + cfo_slope * k
                + cfo_offset
                + 0.05 * breath_amp * breath_sig * math.cos(k * 0.15)
                + 0.03 * motion_amp * math.sin(2.0 * math.pi * motion_freq * t + k * 0.31)
                + self._rng.gauss(0.0, 0.025)
            )
            re = int(max(-127, min(127, round(amp * math.cos(phase)))))
            im = int(max(-127, min(127, round(amp * math.sin(phase)))))
            iq.append(re)
            iq.append(im)

        return CSIFrame(
            node_id=node_id,
            channel=6,
            seq=seq,
            ts_us=int(now * 1_000_000),
            rssi=int(round(rssi_base + rssi_mod + self._rng.gauss(0.0, 0.8))),
            noise_floor=-92,
            sig_mode=1,
            bw=0,
            mac=f"dc:da:0c:53:00:0{node_id}",
            iq=iq,
            received_at=now,
        )
