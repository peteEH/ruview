"""Pure-RF CSI feature extraction and trainable activity/posture classifier (zero cameras)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FEATURE_NAMES: List[str] = [
    "mean_res_abs",
    "std_res",
    "delta_rms",
    "phase_std",
    "amp_slope",
    "subcarrier_skew",
    "low_band_energy",
    "mid_band_energy",
    "high_band_energy",
    "rssi_norm",
]

VALID_LABELS = ("empty", "standing", "breathing", "sitting", "walking", "waving", "lying")


def extract_rf_features(
    residual: List[float],
    san_phase: List[float],
    delta_rms: float,
    recent_breath_series: List[float],
    rssi: int,
) -> List[float]:
    """Compute a compact 10-element pure-RF descriptor from a CSI snapshot & short window."""
    n = max(1, len(residual))
    mean_res_abs = sum(abs(v) for v in residual) / n
    mean_r = sum(residual) / n
    var_r = sum((v - mean_r) ** 2 for v in residual) / n
    std_res = math.sqrt(max(0.0, var_r))

    np_ = max(1, len(san_phase))
    mean_p = sum(san_phase) / np_
    phase_std = math.sqrt(max(0.0, sum((p - mean_p) ** 2 for p in san_phase) / np_))

    # Amplitude slope across subcarriers (high vs low frequency tilt)
    mid = n // 2
    low_sc = sum(abs(v) for v in residual[:mid]) / max(1, mid)
    high_sc = sum(abs(v) for v in residual[mid:]) / max(1, n - mid)
    amp_slope = high_sc - low_sc
    subcarrier_skew = (high_sc / max(0.25, low_sc)) - 1.0

    # Simple multi-band temporal energy proxies from the trailing respiratory/motion series
    seq = recent_breath_series[-40:]
    if len(seq) >= 6:
        s_mean = sum(seq) / len(seq)
        centered = [x - s_mean for x in seq]
        low_band = math.sqrt(sum(x * x for x in centered) / len(centered))
        diffs1 = [centered[i] - centered[i - 1] for i in range(1, len(centered))]
        mid_band = math.sqrt(sum(d * d for d in diffs1) / max(1, len(diffs1)))
        diffs2 = [diffs1[i] - diffs1[i - 1] for i in range(1, len(diffs1))]
        high_band = math.sqrt(sum(d * d for d in diffs2) / max(1, len(diffs2)))
    else:
        low_band = 0.0
        mid_band = 0.0
        high_band = 0.0

    rssi_norm = (float(rssi) + 70.0) / 30.0
    return [
        round(mean_res_abs, 4),
        round(std_res, 4),
        round(delta_rms, 4),
        round(phase_std, 4),
        round(amp_slope, 4),
        round(subcarrier_skew, 4),
        round(low_band, 4),
        round(mid_band, 4),
        round(high_band, 4),
        round(rssi_norm, 4),
    ]


class RFActivityClassifier:
    """Lightweight pure-Python diagonal Gaussian Naive Bayes classifier over RF CSI features.

    Trains in milliseconds from guided pure-RF labeled captures (no PyTorch or cameras required).
    """

    def __init__(self) -> None:
        self.trained: bool = False
        self.feature_mean: List[float] = [0.0] * len(FEATURE_NAMES)
        self.feature_std: List[float] = [1.0] * len(FEATURE_NAMES)
        self.class_means: Dict[str, List[float]] = {}
        self.class_vars: Dict[str, List[float]] = {}
        self.class_counts: Dict[str, int] = {}
        self.total_samples: int = 0
        self.train_accuracy: float = 0.0

    def fit(self, samples: List[Tuple[str, List[float]]]) -> dict:
        if len(samples) < 4:
            raise ValueError("Need at least 4 labeled RF feature samples to train")

        d = len(FEATURE_NAMES)
        n = len(samples)
        xs = [s[1] for s in samples]
        ys = [s[0] for s in samples]

        # Global z-score standardization
        g_mean = [sum(x[j] for x in xs) / n for j in range(d)]
        g_std = [
            max(1e-3, math.sqrt(sum((x[j] - g_mean[j]) ** 2 for x in xs) / n))
            for j in range(d)
        ]
        self.feature_mean = g_mean
        self.feature_std = g_std

        grouped: Dict[str, List[List[float]]] = {}
        for label, vec in samples:
            z = [(vec[j] - g_mean[j]) / g_std[j] for j in range(d)]
            grouped.setdefault(label, []).append(z)

        self.class_means = {}
        self.class_vars = {}
        self.class_counts = {}
        for label, vecs in grouped.items():
            cnt = len(vecs)
            self.class_counts[label] = cnt
            c_mean = [sum(v[j] for v in vecs) / cnt for j in range(d)]
            c_var = [
                max(0.08, sum((v[j] - c_mean[j]) ** 2 for v in vecs) / cnt + 0.05)
                for j in range(d)
            ]
            self.class_means[label] = c_mean
            self.class_vars[label] = c_var

        self.total_samples = n
        self.trained = True

        # Quick self-evaluation on training samples
        correct = 0
        for label, vec in samples:
            pred, _, _ = self.predict(vec)
            if pred == label:
                correct += 1
        self.train_accuracy = round(correct / max(1, n), 3)

        return self.summary()

    def predict(self, vec: List[float]) -> Tuple[str, float, Dict[str, float]]:
        if not self.trained or not self.class_means:
            return "unknown", 0.0, {}

        d = len(FEATURE_NAMES)
        z = [(vec[j] - self.feature_mean[j]) / self.feature_std[j] for j in range(d)]

        log_scores: Dict[str, float] = {}
        for label, c_mean in self.class_means.items():
            c_var = self.class_vars[label]
            prior = math.log(self.class_counts[label] / max(1, self.total_samples))
            ll = 0.0
            for j in range(d):
                diff = z[j] - c_mean[j]
                ll += -0.5 * (math.log(2.0 * math.pi * c_var[j]) + (diff * diff) / c_var[j])
            log_scores[label] = prior + ll

        max_ls = max(log_scores.values())
        exps = {k: math.exp(max(-40.0, v - max_ls)) for k, v in log_scores.items()}
        denom = sum(exps.values()) or 1.0
        probs = {k: round(v / denom, 3) for k, v in sorted(exps.items(), key=lambda x: -x[1])}
        best_label = next(iter(probs))
        return best_label, probs[best_label], probs

    def summary(self) -> dict:
        return {
            "trained": self.trained,
            "total_samples": self.total_samples,
            "classes": self.class_counts,
            "train_accuracy": self.train_accuracy,
            "feature_names": FEATURE_NAMES,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "trained": self.trained,
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "class_means": self.class_means,
            "class_vars": self.class_vars,
            "class_counts": self.class_counts,
            "total_samples": self.total_samples,
            "train_accuracy": self.train_accuracy,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not data.get("trained") or not data.get("class_means"):
                return False
            self.trained = True
            self.feature_mean = list(data["feature_mean"])
            self.feature_std = list(data["feature_std"])
            self.class_means = {k: list(v) for k, v in data["class_means"].items()}
            self.class_vars = {k: list(v) for k, v in data["class_vars"].items()}
            self.class_counts = {k: int(v) for k, v in data["class_counts"].items()}
            self.total_samples = int(data.get("total_samples", 0))
            self.train_accuracy = float(data.get("train_accuracy", 0.0))
            return True
        except Exception:
            return False
