"""Ten handcrafted features per channel, computed on the filtered, re-referenced signal in
microvolts (before any per-segment z-scoring).

  1 log_var            natural log of the segment variance (uV^2)
  2 skewness           third standardised moment
  3 kurtosis           excess kurtosis (Fisher)
  4 spectral_entropy   Shannon entropy of the normalised Welch PSD over 0.5-40 Hz, divided by log(#bins)
  5 hjorth_mobility    sqrt(var(x') / var(x))
  6 hjorth_complexity  mobility(x') / mobility(x)
  7-10 rel_<band>      Welch band power / total 0.5-40 Hz power (delta, theta, alpha, beta)
     (power_mode="absolute": log10 band power in uV^2 instead - ablation)

The segment mean is not used: after 0.5 Hz high-pass filtering it is ~0 for every segment.
"""
import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _band(f, P, lo, hi):
    m = (f >= lo) & (f < hi)
    return _trapz(P[..., m], f[m], axis=-1)


def extract_features(X, fs, cfg):
    """X: [N, C, T] -> F: [N, C*10], names."""
    fc = cfg["features"]
    N, C, T = X.shape
    X = X.astype(np.float64)
    var = X.var(axis=-1)
    dx = np.diff(X, axis=-1)
    ddx = np.diff(dx, axis=-1)
    mob = np.sqrt(dx.var(axis=-1) / var)
    comp = np.sqrt(ddx.var(axis=-1) / dx.var(axis=-1)) / mob
    f, P = welch(X, fs=fs, window="hann", nperseg=fc["welch_nperseg"], noverlap=fc["welch_noverlap"],
                 nfft=fc["welch_nfft"], axis=-1)
    lo, hi = fc["total_band"]
    m = (f >= lo) & (f <= hi)
    Pn = P[..., m] / P[..., m].sum(axis=-1, keepdims=True)
    sent = -(Pn * np.log(Pn + 1e-300)).sum(axis=-1) / np.log(m.sum())
    total = _band(f, P, lo, hi + 1e-9)
    bands = []
    for b in ["delta", "theta", "alpha", "beta"]:
        bp = _band(f, P, *fc["bands"][b])
        bands.append(bp / total if fc["power_mode"] == "relative" else np.log10(bp))
    feats = np.stack([np.log(var), skew(X, axis=-1), kurtosis(X, axis=-1), sent, mob, comp, *bands], axis=-1)
    base = fc["names"] if fc["power_mode"] == "relative" else fc["names"][:6] + ["abs_delta", "abs_theta", "abs_alpha", "abs_beta"]
    names = [f"{c}_{n}" for c in range(C) for n in base]
    return feats.reshape(N, C * 10).astype(np.float64), names


def zscore_segments(X):
    """Per-segment, per-channel z-scoring - EEGNet inputs only."""
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True) + 1e-8
    return ((X - mu) / sd).astype(np.float32)
