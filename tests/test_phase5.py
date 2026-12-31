"""Unit tests for Phase 5: real-hardware DSP filters, per-node isolation, diagnostics, and holdout CV."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

from ruview.dsp_filters import (
    ButterworthBandpass,
    compute_doppler_spectrum,
    hampel_filter_last,
    normalize_agc,
    valid_subcarrier_mask,
)
from ruview.protocol import CSIFrame
from ruview.rf_classifier import RFActivityClassifier
from ruview.signal_processing import CSIPipeline
from ruview.simulator import CSISimulator


def test_valid_subcarrier_mask_excludes_dc_and_guards():
    idx = valid_subcarrier_mask(56)
    assert 0 not in idx and 1 not in idx
    assert 54 not in idx and 55 not in idx
    assert 27 not in idx and 28 not in idx
    assert len(idx) == 50


def test_normalize_agc_stabilizes_gain_step():
    low = [10.0, 20.0, 30.0]
    high = [25.0, 50.0, 75.0]  # 2.5x AGC step
    n_low, s_low = normalize_agc(low, target_mean=20.0)
    n_high, s_high = normalize_agc(high, target_mean=20.0)
    for a, b in zip(n_low, n_high):
        assert abs(a - b) < 1e-6
    assert s_low > s_high


def test_hampel_filter_rejects_impulse_spike():
    series = [1.0, 1.05, 0.98, 1.02, 0.99, 1.01, 25.0]  # huge spike
    cleaned = hampel_filter_last(series, window=7, n_sigma=3.0)
    assert abs(cleaned - 1.01) < 0.2


def test_butterworth_bandpass_passes_breathing_and_attenuates_high_freq():
    fs = 20.0
    n = 240  # 12s
    breath = [math.sin(2.0 * math.pi * 0.25 * (i / fs)) for i in range(n)]  # 15 BPM
    noise = [math.sin(2.0 * math.pi * 4.5 * (i / fs)) for i in range(n)]

    bp = ButterworthBandpass(fs=fs, low_hz=0.10, high_hz=0.55)
    out_b = bp.filter_series(breath)[60:]
    out_n = bp.filter_series(noise)[60:]

    rms_b = math.sqrt(sum(x * x for x in out_b) / len(out_b))
    rms_n = math.sqrt(sum(x * x for x in out_n) / len(out_n))
    assert rms_b > rms_n * 8.0


def test_doppler_spectrum_identifies_dominant_frequency():
    fs = 20.0
    n = 64
    ts = [i / fs for i in range(n)]
    sig = [math.sin(2.0 * math.pi * 2.0 * t) for t in ts]
    bins, dom_hz = compute_doppler_spectrum(sig, ts, n_bins=16, max_hz=5.0)
    assert len(bins) == 16
    assert max(bins) == 1.0
    assert abs(dom_hz - 2.0) <= 0.5


def test_per_node_baseline_isolation_and_diagnostics():
    pipe = CSIPipeline(agc_enabled=False, mask_null_subcarriers=True)
    # Node 1 has flat amplitude ~20, Node 2 has flat amplitude ~50
    iq_n1 = [20, 0] * 56
    iq_n2 = [50, 0] * 56

    for i in range(5):
        f1 = CSIFrame(node_id=1, channel=6, seq=i + 1, ts_us=i * 50000, rssi=-50, noise_floor=-92, sig_mode=1, bw=0, mac="00:00:00:00:00:01", iq=iq_n1, received_at=100.0 + i * 0.05)
        # Skip seq 3 on Node 2 to trigger packet gap diagnostics
        seq2 = i + 1 if i < 2 else i + 3
        f2 = CSIFrame(node_id=2, channel=6, seq=seq2, ts_us=i * 50000, rssi=-55, noise_floor=-92, sig_mode=1, bw=0, mac="00:00:00:00:00:02", iq=iq_n2, received_at=100.02 + i * 0.05)
        pipe.process_frame(f1)
        out2 = pipe.process_frame(f2)

    # Interleaving Node 1 (amp 20) and Node 2 (amp 50) must NOT falsely trigger motion/presence!
    assert out2["present"] is False
    assert out2["motion_index"] < 0.05
    assert out2["diagnostics"]["seq_gaps"] == 2
    assert out2["active_subcarriers"] == 50


def test_rf_classifier_holdout_cv_and_confusion_matrix():
    sim = CSISimulator(num_subcarriers=56, seed=11)
    pipe = CSIPipeline()
    t = 200.0
    sim.set_scenario("empty")
    pipe.start_calibration(20)
    for _ in range(25):
        t += 0.05
        pipe.process_frame(sim.next_frame(ts_override=t), hint_pose="empty")

    samples = []
    for lbl in ("empty", "walking", "sitting"):
        sim.set_scenario(lbl)
        for i in range(40):
            t += 0.05
            out = pipe.process_frame(sim.next_frame(ts_override=t), hint_pose=lbl)
            if i >= 12:
                samples.append((lbl, out["rf_features"]))

    clf = RFActivityClassifier()
    summary = clf.fit(samples, holdout_ratio=0.25)
    assert "val_accuracy" in summary
    assert "confusion_matrix" in summary
    assert "per_class_f1" in summary
    assert summary["val_accuracy"] >= 0.85
    assert set(summary["eval_labels"]) == {"empty", "sitting", "walking"}
