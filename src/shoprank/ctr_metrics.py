"""Metrics and calibration helpers for click-through-rate (pCTR) models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-12


def log_loss(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def normalized_entropy(y, p) -> float:
    """Log loss divided by the log loss of always predicting the average CTR.

    1.0 means no better than the base rate; lower is better. Unlike raw log
    loss it can be compared across datasets with different click rates.
    """
    ctr = float(np.mean(y))
    base = -(ctr * np.log(ctr + _EPS) + (1 - ctr) * np.log(1 - ctr + _EPS))
    return log_loss(y, p) / base


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Per-bin predicted vs observed click rate (data for a reliability diagram)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "pred": p, "obs": y})
    out = df.groupby("bin").agg(n=("obs", "size"), mean_pred=("pred", "mean"), mean_obs=("obs", "mean"))
    return out.reset_index()


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error: bin-size-weighted mean |predicted - observed|."""
    t = reliability_table(y, p, n_bins)
    return float(np.sum(t["n"] / t["n"].sum() * np.abs(t["mean_pred"] - t["mean_obs"])))


def fit_isotonic(p_valid, y_valid) -> IsotonicRegression:
    """Monotone, non-parametric calibrator. Use: calibrated = iso.predict(p_test)."""
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(p_valid, dtype=float), np.asarray(y_valid, dtype=float))
    return iso


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def fit_platt(p_valid, y_valid) -> LogisticRegression:
    """Platt scaling: a 2-parameter logistic fit on the logit of the raw score.

    Use: calibrated = platt.predict_proba(platt_input(p_test))[:, 1]
    """
    lr = LogisticRegression(C=1e6)
    lr.fit(_logit(p_valid).reshape(-1, 1), np.asarray(y_valid, dtype=int))
    return lr


def platt_input(p) -> np.ndarray:
    return _logit(p).reshape(-1, 1)


def undo_negative_downsampling(p, keep_rate: float) -> np.ndarray:
    """Map a probability from a model trained on downsampled negatives back to the true scale.

    keep_rate is the fraction of negatives kept during training.
    q = p / (p + (1 - p) / keep_rate)
    """
    p = np.asarray(p, dtype=float)
    return p / (p + (1 - p) / keep_rate)
