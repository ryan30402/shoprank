import numpy as np
import pytest

from shoprank.abtest import assign_bucket, assign_variant, bootstrap_diff_ci, sample_size_per_arm, welch_ttest
from shoprank.auction import AdCandidate, expected_revenue, run_auction
from shoprank.ctr_metrics import (
    ece, fit_isotonic, fit_platt, log_loss, normalized_entropy, platt_input, undo_negative_downsampling,
)
from shoprank.ips import estimate_propensities, ips_weights
from shoprank.pacing import pacing_summary, simulate_pacing
from shoprank.simulator import click_probs, examination_probs, simulate_clicks


# ---- pCTR metrics and calibration -------------------------------------------------

def test_normalized_entropy_of_base_rate_is_one():
    rng = np.random.default_rng(0)
    y = (rng.random(50_000) < 0.17).astype(int)
    assert normalized_entropy(y, np.full(y.size, y.mean())) == pytest.approx(1.0, abs=1e-9)
    assert log_loss([1, 0], [0.9, 0.1]) == pytest.approx(-np.log(0.9))


def test_calibrators_reduce_ece_of_overconfident_scores():
    rng = np.random.default_rng(1)
    p_true = rng.beta(2, 8, size=60_000)
    y = (rng.random(p_true.size) < p_true).astype(int)
    p_raw = p_true ** 0.5  # systematically too high
    half = p_true.size // 2
    before = ece(y[half:], p_raw[half:])
    iso = fit_isotonic(p_raw[:half], y[:half])
    platt = fit_platt(p_raw[:half], y[:half])
    after_iso = ece(y[half:], iso.predict(p_raw[half:]))
    after_platt = ece(y[half:], platt.predict_proba(platt_input(p_raw[half:]))[:, 1])
    assert before > 0.1
    assert after_iso < 0.02
    assert after_platt < before / 2


def test_undo_negative_downsampling_recovers_true_rate():
    true_p, keep = 0.02, 0.1
    # after keeping 10% of negatives the positive share becomes p / (p + (1 - p) * keep)
    p_down = true_p / (true_p + (1 - true_p) * keep)
    assert undo_negative_downsampling(p_down, keep) == pytest.approx(true_p)


# ---- click simulator and propensities ---------------------------------------------

def test_examination_and_click_probabilities():
    assert examination_probs(4, eta=1.0).tolist() == pytest.approx([1, 1 / 2, 1 / 3, 1 / 4])
    p = click_probs([3, 3, 0], eta=1.0)
    assert p[0] == pytest.approx(0.6) and p[1] == pytest.approx(0.3) and p[2] == pytest.approx(0.02 / 3)


def test_propensities_are_recovered_from_randomized_logs():
    rng = np.random.default_rng(2)
    n_pos, positions, clicks = 8, [], []
    for _ in range(40_000):
        grades = rng.permutation([3, 3, 2, 2, 1, 0, 0, 0])  # random order = randomized experiment
        clicks.extend(simulate_clicks(grades, rng, eta=1.0))
        positions.extend(range(n_pos))
    est = estimate_propensities(positions, clicks, n_pos)
    assert est == pytest.approx(examination_probs(n_pos, 1.0), abs=0.03)
    w = ips_weights([0, 7], est, clip=5.0)
    assert w[0] == pytest.approx(1.0) and w[1] == 5.0


# ---- auction ------------------------------------------------------------------------

def test_gsp_ranks_by_ecpm_and_charges_next_price():
    ads = [
        AdCandidate("a", bid=2.00, pctr=0.05),   # eCPM 100
        AdCandidate("b", bid=1.00, pctr=0.08),   # eCPM 80
        AdCandidate("c", bid=3.00, pctr=0.01),   # eCPM 30
    ]
    w = run_auction(ads, n_slots=2)
    assert [x.ad_id for x in w] == ["a", "b"]
    assert w[0].price == pytest.approx(80 / (1000 * 0.05))   # 1.60: just enough to beat b
    assert w[1].price == pytest.approx(30 / (1000 * 0.08))   # 0.375
    assert all(x.price <= ad.bid for x, ad in zip(w, ads))
    assert expected_revenue(w) == pytest.approx(1.6 * 0.05 + 0.375 * 0.08)


def test_reserve_price_and_relevance_gate():
    ads = [
        AdCandidate("a", bid=2.00, pctr=0.05, relevance=0.9),
        AdCandidate("b", bid=5.00, pctr=0.08, relevance=0.1),  # high bid, irrelevant
        AdCandidate("c", bid=0.20, pctr=0.05, relevance=0.9),  # eCPM 10, below reserve
    ]
    w = run_auction(ads, n_slots=3, reserve_ecpm=40.0, min_relevance=0.5)
    assert [x.ad_id for x in w] == ["a"]
    assert w[0].price == pytest.approx(40 / (1000 * 0.05))  # pays the reserve
    assert run_auction([], n_slots=2) == []


def test_price_never_exceeds_bid_for_random_auctions():
    rng = np.random.default_rng(3)
    for _ in range(200):
        ads = [AdCandidate(str(i), bid=float(rng.uniform(0.1, 5)), pctr=float(rng.uniform(0.001, 0.2))) for i in range(6)]
        winners = run_auction(ads, n_slots=3, reserve_ecpm=float(rng.uniform(0, 20)))
        bids = {a.ad_id: a.bid for a in ads}
        assert all(0 <= w.price <= bids[w.ad_id] + 1e-12 for w in winners)
        assert [w.ecpm for w in winners] == sorted([w.ecpm for w in winners], reverse=True)


# ---- pacing -------------------------------------------------------------------------

def test_throttling_spreads_budget_and_never_overspends():
    hours = np.arange(288)  # 5-minute steps
    traffic = (200 + 150 * np.sin((hours - 72) / 288 * 2 * np.pi)).astype(int)
    budget, cost = 100.0, 0.01  # unthrottled demand is far above the budget
    none = simulate_pacing(traffic, cost, budget, strategy="none")
    paced = simulate_pacing(traffic, cost, budget, strategy="throttle")
    s_none, s_paced = pacing_summary(none, budget), pacing_summary(paced, budget)
    assert none["cum_spend"].max() <= budget + 1e-9 and paced["cum_spend"].max() <= budget + 1e-9
    assert s_none["exhausted_at_day_fraction"] < 0.35           # budget gone in the morning
    assert s_paced["exhausted_at_day_fraction"] is None or s_paced["exhausted_at_day_fraction"] > 0.9
    assert s_paced["utilization"] > 0.9
    assert s_paced["max_abs_gap_vs_target"] < s_none["max_abs_gap_vs_target"]
    with pytest.raises(ValueError):
        simulate_pacing(traffic, cost, budget, strategy="pid")


# ---- A/B testing --------------------------------------------------------------------

def test_assignment_is_deterministic_and_balanced():
    assert assign_bucket("user-1", "exp-a") == assign_bucket("user-1", "exp-a")
    variants = [assign_variant(i, "exp-a") for i in range(20_000)]
    share = variants.count("treatment") / len(variants)
    assert 0.48 < share < 0.52
    other = [assign_variant(i, "exp-b") for i in range(20_000)]
    agree = np.mean([a == b for a, b in zip(variants, other)])
    assert 0.47 < agree < 0.53  # assignments in two experiments are independent


def test_tests_detect_a_real_difference_and_not_a_null_one():
    rng = np.random.default_rng(4)
    c, t = rng.normal(0.50, 0.2, 4000), rng.normal(0.52, 0.2, 4000)
    assert welch_ttest(c, t)["p_value"] < 0.01
    ci = bootstrap_diff_ci(c, t, n_boot=1000)
    assert ci["ci_low"] > 0 and ci["ci_low"] < 0.02 < ci["ci_high"] + 0.01
    aa = bootstrap_diff_ci(c, rng.normal(0.50, 0.2, 4000), n_boot=1000)
    assert aa["ci_low"] < 0 < aa["ci_high"]


def test_sample_size_formula():
    assert sample_size_per_arm(std=1.0, mde=0.1) == 1570
