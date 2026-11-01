"""Post-hoc calibration, fitted on the validation period only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

EPSILON = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, EPSILON, 1 - EPSILON)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


@dataclass
class Calibrator:
    method: str
    model: Any

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        if self.method == "isotonic":
            return np.asarray(self.model.predict(raw), dtype=float)
        return self.model.predict_proba(_logit(raw))[:, 1]


def fit_best(raw: np.ndarray, y: np.ndarray, holdout_share: float = 0.3) -> Calibrator:
    """Compare isotonic and Platt on the end of the period, then refit the winner on all of it."""
    cut = int(len(raw) * (1 - holdout_share))
    fit_raw, fit_y, check_raw, check_y = raw[:cut], y[:cut], raw[cut:], y[cut:]
    candidates = {method: _fit(method, fit_raw, fit_y) for method in ("isotonic", "platt")}
    scores = {
        name: brier_score_loss(check_y, calibrator.transform(check_raw))
        for name, calibrator in candidates.items()
    }
    return _fit(min(scores, key=scores.__getitem__), raw, y)


def _fit(method: str, raw: np.ndarray, y: np.ndarray) -> Calibrator:
    if method == "isotonic":
        model: Any = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw, y)
    else:
        model = LogisticRegression(C=1e6).fit(_logit(raw), y)
    return Calibrator(method, model)
