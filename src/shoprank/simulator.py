"""Position-based click simulator.

P(click at position k) = P(examined at k) * P(click | examined, relevance)
The first factor depends only on position, the second only on the item.
"""
from __future__ import annotations

import numpy as np

# P(click | examined) by integer grade: 0=I, 1=C, 2=S, 3=E. These are assumptions, tune them.
DEFAULT_ATTRACT = {0: 0.02, 1: 0.10, 2: 0.25, 3: 0.60}


def examination_probs(n_positions: int, eta: float = 1.0) -> np.ndarray:
    """theta_k = (1 / k) ** eta for k = 1..n. Larger eta = stronger position bias."""
    return (1.0 / np.arange(1, n_positions + 1)) ** eta


def click_probs(grades, eta: float = 1.0, attract=None) -> np.ndarray:
    attract = DEFAULT_ATTRACT if attract is None else attract
    grades = np.asarray(grades, dtype=int)
    a = np.array([attract[int(g)] for g in grades], dtype=float)
    return examination_probs(len(grades), eta) * a


def simulate_clicks(grades, rng: np.random.Generator, eta: float = 1.0, attract=None) -> np.ndarray:
    """Sample 0/1 clicks for one displayed list. grades are in display order."""
    p = click_probs(grades, eta, attract)
    return (rng.random(len(p)) < p).astype(int)
