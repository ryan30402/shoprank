"""Rewrite the results table in README.md from results/results.csv.

    python scripts/update_readme_table.py

Each table shows the latest row of every (model, setting) pair for one split, so the
README cannot drift from the numbers the scripts logged. Only the tables are replaced;
the text around them is left alone. A split is skipped when the README has no section
for it or results.csv has no rows for it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HEADER = "| Model | Setting | nDCG@10 | nDCG | Recall@100 | MRR@10 |"
SEPARATOR = "| --- | --- | --- | --- | --- | --- |"
METRICS = ["ndcg@10", "ndcg", "recall@100", "mrr@10"]

# README heading that holds the table of each split.
SECTIONS = {"dev": "### Results so far", "test": "### Final test results"}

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
    "cross_encoder_text_a": "Cross-encoder on title + brand + bullet points, half of the train queries",
    "stack": "LambdaMART stacked on two-tower and cross-encoder scores",
    "stack_text": "LambdaMART stacked on two-tower and full-text cross-encoder scores",
    "stack_final": "LambdaMART stacked on two-tower and cross-encoder scores",
    "stack_text_final": "LambdaMART stacked on two-tower and full-text cross-encoder scores",
    "hybrid_ce_text": "End to end: hybrid retrieval, top 100 reranked by the full-text cross-encoder",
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


def replace_table(readme: str, table: list[str], heading: str) -> str | None:
    """Swap the table under `heading` for the new one. None if the README has no such table."""
    lines = readme.split("\n")
    if heading not in lines:
        return None
    start = lines.index(heading) + 1
    while start < len(lines) and lines[start].strip() != HEADER:
        if lines[start].startswith("#"):  # reached the next section without finding a table
            return None
        start += 1
    if start == len(lines):
        return None
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return "\n".join(lines[:start] + table + lines[end:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--readme", default="README.md")
    args = ap.parse_args()

    results = pd.read_csv(args.results)
    path = Path(args.readme)
    old = text = path.read_text(encoding="utf-8")
    for split, heading in SECTIONS.items():
        table = build_table(results, split)
        if len(table) == 2:
            print(f"{split}: no rows in {args.results}, skipped.")
            continue
        new = replace_table(text, table, heading)
        if new is None:
            print(f"{split}: no table under '{heading}' in the README, skipped.")
            continue
        print(f"{split}: {len(table) - 2} rows" + ("" if new != text else " (unchanged)"))
        text = new
    if text != old:
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
