"""A/B experiment helpers: deterministic assignment and significance tests."""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy import stats


def assign_bucket(unit_id, experiment: str, n_buckets: int = 100) -> int:
    """Stable bucket for a unit (user or query id) within one experiment.

    Hashing unit id together with the experiment name gives the same unit the
    same variant on every request, and independent assignments across experiments.
    """
    digest = hashlib.md5(f"{experiment}:{unit_id}".encode()).hexdigest()
    return int(digest, 16) % n_buckets


def assign_variant(unit_id, experiment: str, treatment_share: float = 0.5) -> str:
    return "treatment" if assign_bucket(unit_id, experiment, 10_000) < treatment_share * 10_000 else "control"


def welch_ttest(control, treatment):
    """Difference in means with Welch's t-test (does not assume equal variances)."""
    c, t = np.asarray(control, dtype=float), np.asarray(treatment, dtype=float)
    res = stats.ttest_ind(t, c, equal_var=False)
    return {"diff": float(t.mean() - c.mean()), "t": float(res.statistic), "p_value": float(res.pvalue)}


def bootstrap_diff_ci(control, treatment, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap confidence interval for mean(treatment) - mean(control)."""
    rng = np.random.default_rng(seed)
    c, t = np.asarray(control, dtype=float), np.asarray(treatment, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(t, size=len(t)).mean() - rng.choice(c, size=len(c)).mean()
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(t.mean() - c.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def sample_size_per_arm(std: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Units needed in each arm to detect an absolute difference `mde` in a mean.

    n = 2 * (z_{1-alpha/2} + z_{power})^2 * std^2 / mde^2
    """
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return int(math.ceil(2 * (z_a + z_b) ** 2 * std**2 / mde**2))
