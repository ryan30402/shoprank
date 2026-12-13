"""End-to-end check: rerank a retriever's results with a cross-encoder and score the final list.

    python scripts/rerank_retrieved.py --run runs/hybrid_rrf_dev.parquet \\
        --model models/cross_encoder_text_a --text-col text --max-length 256 --name hybrid_ce_text

The other scripts measure the two stages apart: retrieval in the `full` setting, ranking on
the judged candidates only. This one chains them. It takes the top-k products a retriever
returned for each query, scores every (query, product) pair with a fine-tuned cross-encoder,
reorders the list, and evaluates it in the `full` setting, where a product without a
judgement counts as not relevant.

Three orders of the same candidates are printed:
  retrieved  the retriever's own order (the starting point)
  reranked   the cross-encoder's order (the system's final output; this row is logged)
  oracle     sorted by the true labels (the best any reranker could do with these candidates)
Needs a GPU for the real dataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sentence_transformers.cross_encoder import CrossEncoder

from shoprank.metrics import evaluate
from shoprank.results import log_result


def judged_at_k(run: pd.DataFrame, qrels: pd.DataFrame, k: int = 10) -> float:
    """Share of the top-k results that have a human judgement, averaged over queries."""
    run = run.sample(frac=1.0, random_state=0)  # neutral tie-breaking, as in evaluate()
    top = run.sort_values(["query_id", "score"], ascending=[True, False], kind="stable").groupby("query_id").head(k)
    judged = top.merge(qrels[["query_id", "product_id"]].assign(judged=1.0), on=["query_id", "product_id"], how="left")
    return float(judged["judged"].fillna(0.0).groupby(judged["query_id"]).mean().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="retrieval run: parquet with query_id, product_id, score")
    ap.add_argument("--model", required=True, help="directory of a fine-tuned cross-encoder")
    ap.add_argument("--name", default="hybrid_ce_text")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--text-col", default="product_title", help="must match what the cross-encoder was trained on")
    ap.add_argument("--max-length", type=int, default=128, help="must match what the cross-encoder was trained with")
    ap.add_argument("--k", type=int, default=100, help="candidates per query taken from the retrieval run")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--results", default="results/results.csv")
    args = ap.parse_args()

    data = Path(args.data_dir)
    examples = pd.read_parquet(data / "examples.parquet")
    ex = examples[examples["split"] == args.split]
    qrels = ex[["query_id", "product_id", "gain"]]
    queries = ex.drop_duplicates("query_id")[["query_id", "query"]]

    run = pd.read_parquet(args.run)[["query_id", "product_id", "score"]]
    run = run[run["query_id"].isin(queries["query_id"])]
    missing = set(queries["query_id"]) - set(run["query_id"])
    if missing:
        raise SystemExit(f"{args.run} has no results for {len(missing)} queries of the {args.split} split: wrong run file?")
    run = run.sort_values(["query_id", "score"], ascending=[True, False], kind="stable").groupby("query_id").head(args.k)

    products = pd.read_parquet(data / "products.parquet", columns=["product_id", args.text_col])
    products = products.rename(columns={args.text_col: "product_text"}).drop_duplicates("product_id")
    pairs = run.merge(queries, on="query_id").merge(products, on="product_id", how="left")
    pairs["product_text"] = pairs["product_text"].fillna("")
    del products
    print(f"{len(pairs):,} pairs: {pairs['query_id'].nunique():,} queries x up to {args.k} retrieved products")

    model = CrossEncoder(args.model, max_length=args.max_length)
    scores = model.predict(
        list(zip(pairs["query"], pairs["product_text"])), batch_size=args.batch_size, show_progress_bar=True
    )
    reranked = pairs[["query_id", "product_id"]].assign(score=scores)
    Path(args.runs_dir).mkdir(parents=True, exist_ok=True)
    reranked.to_parquet(Path(args.runs_dir) / f"{args.name}_{args.split}.parquet", index=False)

    # Oracle: the same candidates sorted by their true gain (0 when there is no judgement).
    oracle = pairs[["query_id", "product_id"]].merge(qrels, on=["query_id", "product_id"], how="left")
    oracle = oracle.assign(score=oracle["gain"].fillna(0.0))[["query_id", "product_id", "score"]]

    retrieved = pairs[["query_id", "product_id", "score"]]
    for label, r in [("retrieved", retrieved), ("reranked", reranked), ("oracle", oracle)]:
        summary, _ = evaluate(r, qrels, recall_k=args.k)
        shown = {key: round(value, 4) for key, value in summary.items() if key != "n_queries"}
        print(f"{label:9s} {shown}  judged@10={judged_at_k(r, qrels):.3f}")
        if label == "reranked":
            log_result(args.name, "full", args.split, summary, args.results)
    print(f"logged {args.name} ({args.split}, full setting); n_queries={summary['n_queries']}")


if __name__ == "__main__":
    main()
