"""Unit tests for Phase 3: pure-RF feature extraction, classifier training, and 2D zone heatmap."""

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

from ruview.rf_classifier import FEATURE_NAMES, RFActivityClassifier, extract_rf_features
from ruview.room_layout import DEFAULT_LAYOUT, compute_zone_heatmap
from ruview.signal_processing import CSIPipeline
from ruview.simulator import CSISimulator


def test_extract_rf_features_length_and_finite():
    res = [2.5 * math.sin(k * 0.2) for k in range(56)]
    phase = [0.1 * math.cos(k * 0.3) for k in range(56)]
    breath = [math.sin(i * 0.15) for i in range(40)]
    vec = extract_rf_features(res, phase, delta_rms=1.8, recent_breath_series=breath, rssi=-58)
    assert len(vec) == len(FEATURE_NAMES) == 10
    assert all(math.isfinite(v) for v in vec)


def test_rf_classifier_trains_saves_and_separates_scenarios():
    sim = CSISimulator(num_subcarriers=56, seed=7)
    pipe = CSIPipeline()
    t = 500.0
    sim.set_scenario("empty")
    pipe.start_calibration(30)
    for _ in range(35):
        t += 0.05
        pipe.process_frame(sim.next_frame(ts_override=t), hint_pose="empty", layout=DEFAULT_LAYOUT)

    samples = []
    for lbl in ("empty", "walking", "sitting", "lying"):
        sim.set_scenario(lbl)
        for i in range(35):
            t += 0.05
            out = pipe.process_frame(sim.next_frame(ts_override=t), hint_pose=lbl, layout=DEFAULT_LAYOUT)
            if i >= 10:
                samples.append((lbl, out["rf_features"]))

    clf = RFActivityClassifier()
    summary = clf.fit(samples)
    assert summary["trained"] is True
    assert summary["train_accuracy"] >= 0.85

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rf_classifier.json"
        clf.save(path)
        reloaded = RFActivityClassifier()
        assert reloaded.load(path) is True
        pred, conf, probs = reloaded.predict(samples[-1][1])
        assert pred == "lying"
        assert conf > 0.5
        assert "lying" in probs


def test_zone_heatmap_concentrates_on_active_link():
    grid_north, zone_north = compute_zone_heatmap(
        DEFAULT_LAYOUT, {1: 0.05, 2: 0.95, 3: 0.05}, subject_pos=(0.70, 0.22)
    )
    assert len(grid_north) == 7 and len(grid_north[0]) == 10
    assert "North" in zone_north

    _, zone_clear = compute_zone_heatmap(DEFAULT_LAYOUT, {1: 0.0, 2: 0.0, 3: 0.0})
    assert zone_clear == "Clear"
