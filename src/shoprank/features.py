"""Query-product features for learning to rank."""
from __future__ import annotations

import re

import pandas as pd

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text) -> list[str]:
    return _TOKEN.findall(str(text).lower()) if text is not None else []


# Lexical features computed here. Model scores (two-tower similarity, cross-encoder
# score) are produced by their own scripts and joined in as extra feature files.
FEATURE_NAMES = [
    "bm25_title",
    "bm25_full",
    "title_overlap",
    "query_len",
    "title_len",
    "brand_in_query",
    "has_number",
]


def build_features(pairs: pd.DataFrame, bm25_title, bm25_full) -> pd.DataFrame:
    """One feature row per (query, product) pair, in the order of `pairs`.

    pairs: columns [query_id, query, product_id, product_title, product_brand].
    bm25_title / bm25_full: BM25Index objects over title only / all product text.
    """
    out = pd.DataFrame(index=pairs.index, columns=FEATURE_NAMES, dtype=float)
    for _, grp in pairs.groupby("query_id", sort=False):
        query = grp["query"].iloc[0]
        ids = grp["product_id"].to_numpy()
        out.loc[grp.index, "bm25_title"] = bm25_title.score_pairs(query, ids)
        out.loc[grp.index, "bm25_full"] = bm25_full.score_pairs(query, ids)

    q_tok = pairs["query"].map(_tokens)
    t_tok = pairs["product_title"].map(_tokens)
    out["title_overlap"] = [len(set(q) & set(t)) / max(len(set(q)), 1) for q, t in zip(q_tok, t_tok)]
    out["query_len"] = q_tok.map(len).to_numpy()
    out["title_len"] = t_tok.map(len).to_numpy()
    brand_tok = pairs["product_brand"].map(_tokens)
    out["brand_in_query"] = [float(len(b) > 0 and set(b) <= set(q)) for q, b in zip(q_tok, brand_tok)]
    out["has_number"] = [float(any(tok.isdigit() for tok in q)) for q in q_tok]
    return out


def join_extra_features(pairs: pd.DataFrame, feats: pd.DataFrame, paths) -> tuple[pd.DataFrame, list[str]]:
    """Left-join feature files keyed by (query_id, product_id) onto `feats`.

    Each file is a parquet with query_id, product_id and one or more feature columns.
    Missing pairs become NaN, which LightGBM handles natively.
    Returns (features, names of the added columns).
    """
    added = []
    keys = pairs[["query_id", "product_id"]].reset_index(drop=True)
    feats = feats.reset_index(drop=True)
    for path in paths or []:
        extra = pd.read_parquet(path).drop_duplicates(["query_id", "product_id"])
        cols = [c for c in extra.columns if c not in ("query_id", "product_id")]
        joined = keys.merge(extra, on=["query_id", "product_id"], how="left")
        for c in cols:
            feats[c] = joined[c].to_numpy()
        added += cols
    return feats, added
