"""Generate a tiny synthetic dataset with the same files and columns as ESCI.

Use it to run the whole pipeline in seconds before downloading the real 1.1 GB data:
    python scripts/make_toy_esci.py --out-dir data/toy_raw
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

NOUNS = {
    "running shoes": "socks", "socks": "running shoes",
    "laptop": "laptop bag", "laptop bag": "laptop",
    "phone": "phone case", "phone case": "phone",
    "coffee maker": "coffee beans", "coffee beans": "coffee maker",
    "tent": "sleeping bag", "sleeping bag": "tent",
    "desk lamp": "light bulb", "light bulb": "desk lamp",
}
ATTRS = ["waterproof", "lightweight", "wireless", "organic", "kids", "leather", "portable", "premium"]
BRANDS = ["Acme", "Northwind", "Globex", "Initech", "Umbra"]
COLORS = ["black", "blue", "red", "green"]


def build(seed: int = 0, n_candidates: int = 16):
    rng = np.random.default_rng(seed)
    rows = []
    for i, (noun, attr, brand, color) in enumerate(itertools.product(NOUNS, ATTRS, BRANDS, COLORS)):
        if rng.random() < 0.6:  # keep ~60% of the grid so not every combination exists
            rows.append(
                {
                    "product_id": f"P{i:05d}",
                    "product_title": f"{brand} {attr} {noun} {color}",
                    "product_description": f"A {attr} {noun} made by {brand}.",
                    "product_bullet_point": f"{attr} design\n{color} finish",
                    "product_brand": brand,
                    "product_color": color,
                    "product_locale": "us",
                    "_noun": noun,
                    "_attr": attr,
                }
            )
    products = pd.DataFrame(rows)

    queries = [(f"{a} {n}", n, a, None) for n in NOUNS for a in ATTRS]
    queries += [(f"{b} {n}", n, None, b) for n in NOUNS for b in BRANDS]
    examples, example_id = [], 0
    for qid, (text, noun, attr, brand) in enumerate(queries):
        same_noun = products[products["_noun"] == noun]
        if attr is not None:
            exact = same_noun[same_noun["_attr"] == attr]
        else:
            exact = same_noun[same_noun["product_brand"] == brand]
        subs = same_noun.drop(exact.index)
        comps = products[products["_noun"] == NOUNS[noun]]
        irrel = products[(products["_noun"] != noun) & (products["_noun"] != NOUNS[noun])]
        picks = [
            (exact, "E", 5), (subs, "S", 5), (comps, "C", 2), (irrel, "I", n_candidates - 12),
        ]
        split = "train" if rng.random() < 0.7 else "test"
        for frame, label, n in picks:
            if len(frame) == 0:
                continue
            for pid in frame.sample(min(n, len(frame)), random_state=int(rng.integers(1 << 31)))["product_id"]:
                examples.append(
                    {
                        "example_id": example_id, "query": text, "query_id": qid, "product_id": pid,
                        "product_locale": "us", "esci_label": label, "small_version": 1,
                        "large_version": 1, "split": split,
                    }
                )
                example_id += 1
    return pd.DataFrame(examples), products.drop(columns=["_noun", "_attr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/toy_raw")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    examples, products = build(args.seed)
    examples.to_parquet(out / "shopping_queries_dataset_examples.parquet", index=False)
    products.to_parquet(out / "shopping_queries_dataset_products.parquet", index=False)
    print(f"wrote {len(examples)} judgements, {examples['query_id'].nunique()} queries, {len(products)} products to {out}")


if __name__ == "__main__":
    main()
