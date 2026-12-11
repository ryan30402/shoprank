"""Ranking metrics for graded relevance (ESCI gains).

DCG here uses linear gain (gain / log2(rank + 1)), the trec_eval convention the
official ESCI ranking task uses, not the 2**rel - 1 variant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def dcg(gains, k: int | None = None) -> float:
    g = np.asarray(gains, dtype=float)
    if k is not None:
        g = g[:k]
    if g.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, g.size + 2))
    return float(np.sum(g * discounts))


def ndcg(ranked_gains, judged_gains, k: int | None = None) -> float:
    """nDCG of one ranked list.

    ranked_gains: gains in the order the system returned them.
    judged_gains: gains of every judged item for the query (defines the ideal).
    """
    ideal = dcg(sorted(judged_gains, reverse=True), k)
    return dcg(ranked_gains, k) / ideal if ideal > 0 else 0.0


def recall_at_k(ranked_gains, judged_gains, k: int, rel_threshold: float = 1.0) -> float:
    """Share of relevant items (gain >= threshold) found in the top k. NaN if none exist."""
    n_rel = int(np.sum(np.asarray(judged_gains, dtype=float) >= rel_threshold))
    if n_rel == 0:
        return float("nan")
    found = int(np.sum(np.asarray(ranked_gains, dtype=float)[:k] >= rel_threshold))
    return found / n_rel


def mrr_at_k(ranked_gains, k: int, rel_threshold: float = 1.0) -> float:
    g = np.asarray(ranked_gains, dtype=float)[:k]
    hits = np.flatnonzero(g >= rel_threshold)
    return 1.0 / (hits[0] + 1) if hits.size else 0.0


def evaluate(run: pd.DataFrame, qrels: pd.DataFrame, ndcg_k: int = 10, recall_k: int = 100, tie_seed: int = 0):
    """Score a run against judgements.

    run:   columns [query_id, product_id, score]  (one row per returned item)
    qrels: columns [query_id, product_id, gain]   (one row per judged item)

    Items the run returns that have no judgement count as gain 0. Every query in
    qrels is scored; a query missing from the run scores 0.
    Tied scores are ordered by a seeded shuffle, never by input order: if the
    input happens to list relevant items first, a model that outputs a constant
    score would otherwise look good.
    Returns (summary dict, per-query DataFrame) so results can be sliced later.
    """
    # Keep only the needed columns so a run that already carries a 'gain' column cannot clash.
    run = run[["query_id", "product_id", "score"]]
    merged = run.merge(qrels[["query_id", "product_id", "gain"]], on=["query_id", "product_id"], how="left")
    merged["gain"] = merged["gain"].fillna(0.0)
    merged = merged.sample(frac=1.0, random_state=tie_seed)  # neutral tie-breaking
    merged = merged.sort_values(["query_id", "score"], ascending=[True, False], kind="stable")
    ranked = merged.groupby("query_id", sort=False)["gain"].apply(np.asarray).to_dict()
    judged = qrels.groupby("query_id", sort=False)["gain"].apply(np.asarray).to_dict()

    rows = []
    for qid, j in judged.items():
        r = ranked.get(qid, np.zeros(0))
        rows.append(
            {
                "query_id": qid,
                f"ndcg@{ndcg_k}": ndcg(r, j, ndcg_k),
                "ndcg": ndcg(r, j, None),
                f"recall@{recall_k}": recall_at_k(r, j, recall_k),
                "mrr@10": mrr_at_k(r, 10),
            }
        )
    per_query = pd.DataFrame(rows)
    summary = {c: float(per_query[c].mean()) for c in per_query.columns if c != "query_id"}
    summary["n_queries"] = int(len(per_query))
    return summary, per_query
