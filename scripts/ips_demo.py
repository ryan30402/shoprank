"""Position-bias demo: train a ranker on simulated clicks with and without IPS weights.

    python scripts/ips_demo.py

Synthetic and self-contained. The logging policy ranks by a feature (x2) that has
nothing to do with relevance, so clicks pile up on whatever x2 put on top.
  naive  - LambdaMART on raw clicks
  ips    - same, clicked rows weighted by 1 / estimated examination propensity
  oracle - trained on the true grades (upper bound, impossible with real logs)
All three are scored against the true grades of fresh queries.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from shoprank.data import LABEL_GAIN
from shoprank.ips import estimate_propensities, ips_weights
from shoprank.ltr import train_lambdamart
from shoprank.metrics import evaluate
from shoprank.simulator import simulate_clicks

N_DOCS = 10


def make_queries(n_queries: int, rng):
    X = rng.normal(size=(n_queries * N_DOCS, 5))
    rel = X[:, 0] + X[:, 1] + rng.normal(0, 0.3, len(X))            # true relevance uses x0, x1
    grade = np.digitize(rel, [-0.5, 0.5, 1.5])                        # grades 0..3
    qid = np.repeat(np.arange(n_queries), N_DOCS)
    return X, grade, qid


def log_clicks(X, grade, qid, rng, eta, randomize=False):
    """Show each query's docs in the logging policy's order and sample clicks."""
    legacy = rng.random(len(X)) if randomize else X[:, 2] + 0.2 * X[:, 0]
    position = np.empty(len(X), dtype=int)
    clicks = np.empty(len(X), dtype=int)
    for start in range(0, len(X), N_DOCS):
        sl = slice(start, start + N_DOCS)
        order = np.argsort(-legacy[sl])
        pos = np.empty(N_DOCS, dtype=int)
        pos[order] = np.arange(N_DOCS)
        position[sl] = pos
        shown_clicks = simulate_clicks(grade[sl][order], rng, eta=eta)
        clicks[sl] = shown_clicks[pos]
    return position, clicks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-queries", type=int, default=20000)
    ap.add_argument("--test-queries", type=int, default=2000)
    ap.add_argument("--eta", type=float, default=1.0, help="position-bias strength of the simulator")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        X, grade, qid = make_queries(args.train_queries, rng)
        Xv, gv, qv = make_queries(2000, rng)
        Xt, gt, qt = make_queries(args.test_queries, rng)

        # A small slice of traffic in random order is enough to estimate propensities.
        Xr, gr, qr = make_queries(3000, rng)
        pos_r, clk_r = log_clicks(Xr, gr, qr, rng, args.eta, randomize=True)
        prop = estimate_propensities(pos_r, clk_r, N_DOCS)

        pos, clk = log_clicks(X, grade, qid, rng, args.eta)
        pos_v, clk_v = log_clicks(Xv, gv, qv, rng, args.eta)
        click_params = {"label_gain": [0.0, 1.0], "min_data_in_leaf": 20}
        w = np.where(clk == 1, ips_weights(pos, prop, clip=20.0), 1.0)
        models = {
            "naive": train_lambdamart(X, clk, qid, Xv, clk_v, qv, params=click_params),
            "ips": train_lambdamart(X, clk, qid, Xv, clk_v, qv, weight_train=w, params=click_params),
            "oracle": train_lambdamart(X, grade, qid, Xv, gv, qv, params={"min_data_in_leaf": 20}),
        }
        qrels = pd.DataFrame({"query_id": qt, "product_id": np.arange(len(qt)), "gain": np.asarray(LABEL_GAIN)[gt]})
        for name, model in models.items():
            summary, _ = evaluate(qrels.assign(score=model.predict(Xt)), qrels)
            imp = model.feature_importance(importance_type="gain")
            rows.append({"seed": seed, "model": name, "ndcg@10": summary["ndcg@10"], "x2_importance_share": imp[2] / imp.sum()})

    out = pd.DataFrame(rows)
    print("estimated propensities:", np.round(prop, 2))
    print(out.groupby("model")[["ndcg@10", "x2_importance_share"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
