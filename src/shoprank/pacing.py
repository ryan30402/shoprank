"""Budget pacing simulation for one campaign over one day."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_pacing(
    requests_per_step,
    cost_per_request: float,
    budget: float,
    strategy: str = "throttle",
    adjust: float = 0.1,
    min_rate: float = 0.01,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate spend over a day split into time steps.

    requests_per_step[t]: auctions the campaign is eligible for in step t.
    cost_per_request: average spend if the campaign enters one auction (win rate * pCTR * CPC).
    strategy:
      "none"     - enter every auction until the budget is gone.
      "throttle" - probabilistic throttling: enter each auction with probability
                   pass_rate, and move pass_rate up or down by `adjust` each step
                   depending on whether spend is behind or ahead of the target curve.
    The target curve is proportional to traffic, so spend follows demand through the day.
    Spend is hard-capped at the budget in every strategy.
    """
    if strategy not in ("none", "throttle"):
        raise ValueError(f"unknown strategy: {strategy}")
    rng = np.random.default_rng(seed)
    req = np.asarray(requests_per_step, dtype=int)
    target_curve = budget * np.cumsum(req) / max(req.sum(), 1)

    spent, pass_rate, rows = 0.0, 1.0, []
    for t, n in enumerate(req):
        rate = 1.0 if strategy == "none" else pass_rate
        entered = rng.binomial(n, rate) if spent < budget else 0
        spend = min(entered * cost_per_request, budget - spent)
        spent += spend
        rows.append(
            {"step": t, "requests": int(n), "pass_rate": rate, "entered": int(entered),
             "spend": spend, "cum_spend": spent, "target": float(target_curve[t])}
        )
        if strategy == "throttle":
            pass_rate *= (1 - adjust) if spent > target_curve[t] else (1 + adjust)
            pass_rate = float(np.clip(pass_rate, min_rate, 1.0))
    return pd.DataFrame(rows)


def pacing_summary(df: pd.DataFrame, budget: float) -> dict:
    """Headline numbers: how much was spent, and how early the budget ran out."""
    exhausted = df.index[df["cum_spend"] >= budget * 0.999]
    exhausted_at = (exhausted[0] + 1) / len(df) if len(exhausted) else None
    return {
        "utilization": float(df["cum_spend"].iloc[-1] / budget),
        "exhausted_at_day_fraction": exhausted_at,
        "max_abs_gap_vs_target": float(np.max(np.abs(df["cum_spend"] - df["target"])) / budget),
    }
