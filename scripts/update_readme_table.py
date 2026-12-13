"""Rewrite the results table in README.md from results/results.csv.

    python scripts/update_readme_table.py

The table shows the latest row of every (model, setting) pair for one split, so the
README cannot drift from the numbers the scripts logged. Only the table is replaced;
the text around it is left alone.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HEADER = "| Model | Setting | nDCG@10 | nDCG | Recall@100 | MRR@10 |"
SEPARATOR = "| --- | --- | --- | --- | --- | --- |"
METRICS = ["ndcg@10", "ndcg", "recall@100", "mrr@10"]

# Display names. A model without an entry is shown under its raw name.
LABELS = {
    "random": "Random order",
    "bm25_title": "BM25, title only",
    "bm25_full": "BM25, title + brand + bullet points",
    "two_tower_zero_shot": "Two-tower, zero-shot (all-MiniLM-L6-v2)",
    "two_tower_inbatch": "Two-tower, fine-tuned (in-batch negatives)",
    "two_tower_hard": "Two-tower, fine-tuned (hard negatives)",
    "two_tower_hard_es": "Two-tower, fine-tuned (hard negatives, E+S positives)",
    "hybrid_rrf": "Hybrid RRF: BM25 + two-tower (hard negatives)",
    "hybrid_rrf_inbatch": "Hybrid RRF: BM25 + two-tower (in-batch negatives)",
    "lambdamart_lexical": "LambdaMART, lexical features",
    "lambdamart_dense": "LambdaMART, lexical features + two-tower similarity",
    "cross_encoder": "Cross-encoder",
    "cross_encoder_a": "Cross-encoder, trained on half of the train queries",
    "stack": "LambdaMART stacked on two-tower and cross-encoder scores",
}


def build_table(results: pd.DataFrame, split: str = "dev") -> list[str]:
    """Markdown lines of the table: one row per (model, setting), models in order of first run."""
    rows = results[results["split"] == split]
    first_seen = {model: i for i, model in enumerate(rows["model"].drop_duplicates())}
    rows = rows.drop_duplicates(["model", "setting"], keep="last")  # a rerun replaces the older row
    rows = rows.assign(
        model_order=rows["model"].map(first_seen),
        setting_order=(rows["setting"] != "rerank").astype(int),  # rerank before full
    ).sort_values(["model_order", "setting_order"], kind="stable")

    lines = [HEADER, SEPARATOR]
    for row in rows.to_dict("records"):
        label = LABELS.get(row["model"], row["model"])
        values = " | ".join(f"{row[m]:.4f}" for m in METRICS)
        lines.append(f"| {label} | {row['setting']} | {values} |")
    return lines


def replace_table(readme: str, table: list[str]) -> str:
    """Swap the block of table lines that starts at HEADER for the new table."""
    lines = readme.split("\n")
    starts = [i for i, line in enumerate(lines) if line.strip() == HEADER]
    if len(starts) != 1:
        raise SystemExit(f"expected exactly one results table in the README, found {len(starts)}")
    start = end = starts[0]
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return "\n".join(lines[:start] + table + lines[end:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()

    table = build_table(pd.read_csv(args.results), args.split)
    path = Path(args.readme)
    old = path.read_text(encoding="utf-8")
    new = replace_table(old, table)
    if new == old:
        print("README table already up to date.")
    else:
        path.write_text(new, encoding="utf-8")
        print(f"README table rewritten with {len(table) - 2} rows.")


if __name__ == "__main__":
    main()
