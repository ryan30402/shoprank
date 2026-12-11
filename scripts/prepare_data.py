"""Filter ESCI to one locale, add a dev split, and write processed parquet files.

    python scripts/prepare_data.py --raw-dir data/esci-data/shopping_queries_dataset --out-dir data/processed
"""
from __future__ import annotations

import argparse
from pathlib import Path

from shoprank.data import add_dev_split, load_esci, product_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--locale", default="us")
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    examples, products = load_esci(args.raw_dir, locale=args.locale, small_version=True)
    examples = add_dev_split(examples, dev_frac=args.dev_frac, seed=args.seed)
    products = products.assign(text=product_text(products))

    # A query must never appear in two splits.
    assert examples.groupby("query_id")["split"].nunique().max() == 1

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    examples.to_parquet(out / "examples.parquet", index=False)
    products.to_parquet(out / "products.parquet", index=False)

    print(f"products: {len(products):,}")
    for split, grp in examples.groupby("split"):
        print(f"{split:5s} queries={grp['query_id'].nunique():,} judgements={len(grp):,}")
    print("label share:", examples["esci_label"].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
