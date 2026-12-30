"""Probability Calibration (Temperature Scaling) & ECE (PRD Section 5.5)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across M=10 equal-width bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = max(len(y_true), 1)
    err = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(probs[mask]))
        err += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(err)


class TemperatureScaler:
    """Fits a single positive temperature T on validation logits by minimising NLL."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def fit(self, val_logits: np.ndarray, val_y: np.ndarray) -> TemperatureScaler:
        def nll(t: float) -> float:
            p = np.clip(sigmoid(val_logits / t), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p)))

        res = minimize_scalar(nll, bounds=(0.15, 6.0), method="bounded")
        self.temperature = float(res.x)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return sigmoid(logits / self.temperature)