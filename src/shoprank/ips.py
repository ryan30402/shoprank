"""Position-bias estimation and inverse propensity weights."""
from __future__ import annotations

import numpy as np


def estimate_propensities(positions, clicks, n_positions: int) -> np.ndarray:
    """Estimate examination propensities from logs where results were shown in random order.

    Under random ordering every position sees the same average relevance, so the
    click rate per position is proportional to the examination probability.
    Returns propensities normalised so that position 0 has propensity 1.
    positions are 0-based.
    """
    positions = np.asarray(positions, dtype=int)
    clicks = np.asarray(clicks, dtype=float)
    shown = np.bincount(positions, minlength=n_positions).astype(float)
    clicked = np.bincount(positions, weights=clicks, minlength=n_positions)
    ctr = np.divide(clicked, shown, out=np.zeros(n_positions), where=shown > 0)
    if ctr[0] <= 0:
        raise ValueError("no clicks at position 0; collect more randomized traffic")
    return ctr / ctr[0]


def ips_weights(positions, propensities, clip: float = 10.0) -> np.ndarray:
    """1 / propensity for each logged impression, clipped to limit variance."""
    prop = np.asarray(propensities, dtype=float)[np.asarray(positions, dtype=int)]
    w = 1.0 / np.maximum(prop, 1e-6)
    return np.minimum(w, clip)
