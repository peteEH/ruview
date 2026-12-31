"""Real-time Wi-Fi CSI signal filtering: Hampel outlier rejection, biquad bandpass, AGC norm, and STFT."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple


def valid_subcarrier_mask(n_sub: int) -> List[int]:
    """Return indices of active OFDM data subcarriers, excluding DC & outer guard bins."""
    if n_sub < 16:
        return list(range(n_sub))
    # For standard 56 or 64-bin ESP32 HT20/L-LTF captures, drop outer guard bins and center DC bin(s)
    guard = 2 if n_sub <= 64 else 4
    mid = n_sub // 2
    dc_bins = {mid} if n_sub % 2 == 1 else {mid - 1, mid}
    return [k for k in range(guard, n_sub - guard) if k not in dc_bins]


def normalize_agc(amps: List[float], target_mean: float = 20.0) -> Tuple[List[float], float]:
    """Normalize per-packet subcarrier amplitudes to mitigate ESP32 AGC step jumps.

    Returns (normalized_amps, gain_scale).
    """
    if not amps:
        return [], 1.0
    mean_val = sum(amps) / len(amps)
    if mean_val < 1e-3:
        return list(amps), 1.0
    scale = target_mean / mean_val
    return [a * scale for a in amps], round(scale, 4)


def hampel_filter_last(series: List[float], window: int = 7, n_sigma: float = 3.0) -> float:
    """Replace an impulse spike on the latest sample using rolling median/MAD."""
    if not series:
        return 0.0
    tail = series[-max(3, window):]
    val = tail[-1]
    s = sorted(tail)
    med = s[len(s) // 2]
    abs_devs = sorted(abs(x - med) for x in tail)
    mad = abs_devs[len(abs_devs) // 2]
    thresh = n_sigma * 1.4826 * mad
    if mad > 1e-6 and abs(val - med) > thresh:
        return med
    return val


class BiquadFilter:
    """Direct Form II Transposed biquad filter (pure stdlib, real-time safe)."""

    def __init__(self, b0: float, b1: float, b2: float, a1: float, a2: float) -> None:
        self.b0, self.b1, self.b2 = b0, b1, b2
        self.a1, self.a2 = a1, a2
        self.z1 = 0.0
        self.z2 = 0.0

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def step(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


def _butterworth_hp(fs: float, fc: float) -> BiquadFilter:
    wc = math.tan(math.pi * max(0.01, min(fc, fs * 0.45)) / fs)
    k = math.sqrt(2.0)
    norm = 1.0 / (1.0 + k * wc + wc * wc)
    b0 = 1.0 * norm
    b1 = -2.0 * norm
    b2 = 1.0 * norm
    a1 = 2.0 * (wc * wc - 1.0) * norm
    a2 = (1.0 - k * wc + wc * wc) * norm
    return BiquadFilter(b0, b1, b2, a1, a2)


def _butterworth_lp(fs: float, fc: float) -> BiquadFilter:
    wc = math.tan(math.pi * max(0.01, min(fc, fs * 0.45)) / fs)
    k = math.sqrt(2.0)
    norm = 1.0 / (1.0 + k * wc + wc * wc)
    b0 = wc * wc * norm
    b1 = 2.0 * b0
    b2 = b0
    a1 = 2.0 * (wc * wc - 1.0) * norm
    a2 = (1.0 - k * wc + wc * wc) * norm
    return BiquadFilter(b0, b1, b2, a1, a2)


class ButterworthBandpass:
    """4th-order cascaded 2nd-order Butterworth bandpass filter (HP + LP)."""

    def __init__(self, fs: float = 20.0, low_hz: float = 0.1, high_hz: float = 0.55) -> None:
        self.fs = max(2.0, fs)
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.hp = _butterworth_hp(self.fs, low_hz)
        self.lp = _butterworth_lp(self.fs, high_hz)

    def reset(self) -> None:
        self.hp.reset()
        self.lp.reset()

    def process(self, x: float) -> float:
        return self.lp.step(self.hp.step(x))

    def filter_series(self, samples: List[float]) -> List[float]:
        """Run zero-state forward pass across a batch series."""
        self.reset()
        return [self.process(x) for x in samples]


def compute_doppler_spectrum(
    samples: List[float],
    timestamps: List[float],
    n_bins: int = 16,
    max_hz: float = 5.0,
) -> Tuple[List[float], float]:
    """Compute a lightweight Hann-windowed DFT magnitude profile over [0, max_hz].

    Returns (normalized_bins[n_bins], dominant_hz).
    """
    n = len(samples)
    if n < 16 or len(timestamps) != n:
        return [0.0] * n_bins, 0.0
    duration = timestamps[-1] - timestamps[0]
    if duration < 0.8:
        return [0.0] * n_bins, 0.0
    fs = (n - 1) / duration
    if fs < 2.0:
        return [0.0] * n_bins, 0.0

    # Use trailing window up to 64 samples
    w_samples = samples[-64:]
    m = len(w_samples)
    mean_v = sum(w_samples) / m
    # Hann window
    windowed = [
        (w_samples[i] - mean_v) * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / max(1, m - 1)))
        for i in range(m)
    ]

    nyq = min(max_hz, fs * 0.48)
    mags: List[float] = []
    freqs: List[float] = []
    for b in range(n_bins):
        f = (b + 1) * nyq / n_bins
        freqs.append(f)
        re = 0.0
        im = 0.0
        w_ang = 2.0 * math.pi * f / fs
        for idx, x in enumerate(windowed):
            ang = w_ang * idx
            re += x * math.cos(ang)
            im -= x * math.sin(ang)
        mags.append(math.hypot(re, im) / m)

    peak = max(mags) if mags else 0.0
    if peak < 1e-6:
        return [0.0] * n_bins, 0.0

    dom_idx = mags.index(peak)
    norm_bins = [round(v / peak, 3) for v in mags]
    return norm_bins, round(freqs[dom_idx], 2)


def compute_band_energies_dft(
    samples: List[float],
    timestamps: List[float],
) -> Tuple[float, float, float]:
    """Compute breathing (0.1-0.55 Hz), gesture (0.55-1.8 Hz), and walking/fast (1.8-4.5 Hz) energy."""
    n = len(samples)
    if n < 16 or len(timestamps) != n:
        return 0.0, 0.0, 0.0
    duration = timestamps[-1] - timestamps[0]
    if duration < 0.8:
        return 0.0, 0.0, 0.0
    fs = (n - 1) / duration
    if fs < 4.0:
        return 0.0, 0.0, 0.0

    w = samples[-64:]
    m = len(w)
    mean_v = sum(w) / m
    centered = [
        (w[i] - mean_v) * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / max(1, m - 1)))
        for i in range(m)
    ]

    def _band_avg(f_lo: float, f_hi: float, steps: int = 5) -> float:
        hi = min(f_hi, fs * 0.48)
        if hi <= f_lo:
            return 0.0
        total = 0.0
        for s in range(steps):
            f = f_lo + (hi - f_lo) * (s + 0.5) / steps
            re = 0.0
            im = 0.0
            w_ang = 2.0 * math.pi * f / fs
            for idx, x in enumerate(centered):
                ang = w_ang * idx
                re += x * math.cos(ang)
                im -= x * math.sin(ang)
            total += math.hypot(re, im) / m
        return total / steps

    return (
        round(_band_avg(0.10, 0.55), 4),
        round(_band_avg(0.55, 1.80), 4),
        round(_band_avg(1.80, 4.50), 4),
    )
