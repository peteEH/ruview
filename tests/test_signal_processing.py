"""Unit tests for RuView DSP pipeline: phase sanitization, presence, and breathing BPM."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

from ruview.signal_processing import CSIPipeline, estimate_breathing_bpm, sanitize_phase
from ruview.simulator import CSISimulator


def test_sanitize_phase_removes_linear_slope():
    # Pure linear ramp + offset should collapse to ~0 after sanitization
    raw = [((0.15 * k + 0.7) + math.pi) % (2 * math.pi) - math.pi for k in range(56)]
    cleaned = sanitize_phase(raw)
    max_err = max(abs(v) for v in cleaned)
    assert max_err < 1e-6


def test_breathing_estimator_recovers_16_bpm():
    fs = 20.0
    n = 200  # 10 seconds
    target_bpm = 16.0
    freq = target_bpm / 60.0
    timestamps = [i / fs for i in range(n)]
    samples = [math.sin(2.0 * math.pi * freq * t) for t in timestamps]

    bpm, conf = estimate_breathing_bpm(samples, timestamps)
    assert bpm is not None
    assert abs(bpm - target_bpm) <= 2.0
    assert conf > 0.5


def test_pipeline_presence_and_empty_calibration():
    sim = CSISimulator(num_subcarriers=56, seed=123)
    pipe = CSIPipeline(presence_threshold=0.30)

    # Calibrate on empty room
    sim.set_scenario("empty")
    pipe.start_calibration(40)
    t = 100.0
    empty_out = None
    for _ in range(45):
        t += 0.05
        empty_out = pipe.process_frame(sim.next_frame(ts_override=t), hint_pose="empty")

    assert empty_out is not None
    assert empty_out["present"] is False
    assert empty_out["pose"] == "empty"

    # Switch to walking and verify presence triggers
    sim.set_scenario("walking")
    walk_out = None
    for _ in range(25):
        t += 0.05
        walk_out = pipe.process_frame(sim.next_frame(ts_override=t), hint_pose="walking")

    assert walk_out is not None
    assert walk_out["present"] is True
    assert walk_out["pose"] == "walking"
    assert len(walk_out["keypoints"]) == 17
