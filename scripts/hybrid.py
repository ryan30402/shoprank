"""Fuse two saved runs with Reciprocal Rank Fusion and evaluate.

    python scripts/hybrid.py --run-a runs/bm25_full_dev.parquet --run-b runs/dense_dev.parquet --name hybrid_rrf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from shoprank.fusion import rrf
from shoprank.metrics import evaluate
from shoprank.results import log_result


def ranked_lists(run: pd.DataFrame) -> dict:
    run = run.sort_values(["query_id", "score"], ascending=[True, False], kind="stable")
    return run.groupby("query_id", sort=False)["product_id"].apply(list).to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--name", default="hybrid_rrf")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--results", default="results/results.csv")
    args = ap.parse_args()

    a, b = ranked_lists(pd.read_parquet(args.run_a)), ranked_lists(pd.read_parquet(args.run_b))
    rows = []
    for qid in sorted(set(a) | set(b)):
        for doc_id, score in rrf([a.get(qid, []), b.get(qid, [])], k=args.rrf_k, top_n=args.k):
            rows.append((qid, doc_id, score))
    fused = pd.DataFrame(rows, columns=["query_id", "product_id", "score"])
    fused.to_parquet(Path(args.run_a).parent / f"{args.name}_{args.split}.parquet", index=False)

    examples = pd.read_parquet(Path(args.data_dir) / "examples.parquet")
    qrels = examples.loc[examples["split"] == args.split, ["query_id", "product_id", "gain"]]
    summary, _ = evaluate(fused, qrels, recall_k=args.k)
    log_result(args.name, "full", args.split, summary, args.results)
    print(args.name, summary)


if __name__ == "__main__":
    main()
