"""Write the small product file the demo container serves.

    python scripts/make_serving_data.py --data-dir data/processed --out-dir data/serving

Keeps only products that have at least one judgement, so the image stays small and the
index builds quickly at startup.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="data/serving")
    args = ap.parse_args()

    data = Path(args.data_dir)
    examples = pd.read_parquet(data / "examples.parquet", columns=["product_id"])
    products = pd.read_parquet(data / "products.parquet")
    serving = products[products["product_id"].isin(set(examples["product_id"]))]
    serving = serving[["product_id", "product_title", "text"]].reset_index(drop=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    serving.to_parquet(out / "products.parquet", index=False)
    size_mb = (out / "products.parquet").stat().st_size / 1e6
    print(f"wrote {len(serving):,} of {len(products):,} products to {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
