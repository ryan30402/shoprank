"""Loading and splitting the Amazon Shopping Queries (ESCI) dataset.

Official files (github.com/amazon-science/esci-data, stored with Git LFS):
  shopping_queries_dataset_examples.parquet  - one row per (query, product) judgement
  shopping_queries_dataset_products.parquet  - one row per (product, locale)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Gains used by the official Task 1 nDCG.
ESCI_GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
# Integer grades for LightGBM (labels must be ints); LABEL_GAIN[grade] is the gain.
ESCI_GRADE = {"I": 0, "C": 1, "S": 2, "E": 3}
LABEL_GAIN = [0.0, 0.01, 0.1, 1.0]

EXAMPLES_FILE = "shopping_queries_dataset_examples.parquet"
PRODUCTS_FILE = "shopping_queries_dataset_products.parquet"


def load_esci(data_dir: str | Path, locale: str = "us", small_version: bool = True):
    """Return (examples, products) filtered to one locale.

    small_version=True keeps the reduced set used by the official ranking task.
    """
    data_dir = Path(data_dir)
    examples = pd.read_parquet(data_dir / EXAMPLES_FILE)
    products = pd.read_parquet(data_dir / PRODUCTS_FILE)

    examples = examples[examples["product_locale"] == locale]
    if small_version:
        examples = examples[examples["small_version"] == 1]
    products = products[products["product_locale"] == locale]

    examples = examples.assign(
        gain=examples["esci_label"].map(ESCI_GAIN).astype(float),
        grade=examples["esci_label"].map(ESCI_GRADE).astype(int),
    ).reset_index(drop=True)
    products = products.drop_duplicates("product_id").reset_index(drop=True)
    return examples, products


def add_dev_split(examples: pd.DataFrame, dev_frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    """Move a fraction of *train queries* to a new 'dev' split.

    The split is by query_id, so every judgement of a query lands in the same
    split. Splitting by row would leak a query's other judgements into training.
    """
    out = examples.copy()
    train_qids = np.sort(out.loc[out["split"] == "train", "query_id"].unique())
    rng = np.random.default_rng(seed)
    n_dev = int(round(len(train_qids) * dev_frac))
    dev_qids = set(rng.choice(train_qids, size=n_dev, replace=False).tolist())
    out.loc[out["query_id"].isin(dev_qids), "split"] = "dev"
    return out


def product_text(products: pd.DataFrame, fields=("product_title", "product_brand", "product_bullet_point")) -> pd.Series:
    """Concatenate product fields into one searchable string."""
    parts = [products[f].fillna("").astype(str) for f in fields]
    text = parts[0]
    for p in parts[1:]:
        text = text + " " + p
    return text.str.replace(r"\s+", " ", regex=True).str.strip()
