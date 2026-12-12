"""Bi-encoder (two-tower) retrieval: encode products and queries, search with FAISS, evaluate.

    # zero-shot
    python scripts/dense_retrieval.py --model sentence-transformers/all-MiniLM-L6-v2 --name two_tower_zero_shot
    # after fine-tuning
    python scripts/dense_retrieval.py --model models/two_tower --name two_tower_ft

Writes:
  runs/<name>_<split>.parquet          top-k run for the full-retrieval setting
  features/<name>_pairs.parquet        cosine similarity of every judged pair (an LTR feature)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from shoprank.metrics import evaluate
from shoprank.results import log_result

PAIR_CHUNK = 100_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--name", default="two_tower_zero_shot")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--text-col", default="product_title")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-seq-length", type=int, default=64)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--results", default="results/results.csv")
    args = ap.parse_args()

    data = Path(args.data_dir)
    examples = pd.read_parquet(data / "examples.parquet")
    # Only the id and the text to encode: the other text columns take several GB of RAM.
    products = pd.read_parquet(data / "products.parquet", columns=["product_id", args.text_col])

    model = SentenceTransformer(args.model)
    model.max_seq_length = args.max_seq_length
    encode = dict(batch_size=args.batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)

    # Normalised vectors + inner product = cosine similarity.
    p_emb = np.asarray(model.encode(products[args.text_col].fillna("").tolist(), **encode), dtype="float32")
    all_queries = examples.drop_duplicates("query_id")[["query_id", "query", "split"]].reset_index(drop=True)
    q_emb = np.asarray(model.encode(all_queries["query"].tolist(), **encode), dtype="float32")

    index = faiss.IndexFlatIP(p_emb.shape[1])  # exact search; swap for HNSW when latency matters
    index.add(p_emb)

    # Full-retrieval setting on the evaluation split.
    eval_q = all_queries.index[all_queries["split"] == args.split].to_numpy()
    k = min(args.k, len(products))
    scores, idx = index.search(q_emb[eval_q], k)
    del index  # the index holds a second copy of the product vectors; free it before the next step
    full_run = pd.DataFrame(
        {
            "query_id": np.repeat(all_queries.loc[eval_q, "query_id"].to_numpy(), k),
            "product_id": products["product_id"].to_numpy()[idx.reshape(-1)],
            "score": scores.reshape(-1),
        }
    )
    Path(args.runs_dir).mkdir(parents=True, exist_ok=True)
    full_run.to_parquet(Path(args.runs_dir) / f"{args.name}_{args.split}.parquet", index=False)
    ex = examples[examples["split"] == args.split]
    qrels = ex[["query_id", "product_id", "gain"]]
    summary, _ = evaluate(full_run, qrels, recall_k=k)
    log_result(args.name, "full", args.split, summary, args.results)
    print(f"{args.name} full  ", summary)

    # Cosine similarity of every judged pair, all splits: rerank-setting score and LTR feature.
    q_pos = pd.Series(all_queries.index, index=all_queries["query_id"])
    p_pos = pd.Series(products.index, index=products["product_id"])
    qi = q_pos.loc[examples["query_id"]].to_numpy()
    pi = p_pos.loc[examples["product_id"]].to_numpy()
    # In chunks: gathering all 600K pairs at once would copy about 2 GB of vectors.
    sim = np.empty(len(examples), dtype="float32")
    for start in range(0, len(examples), PAIR_CHUNK):
        chunk = slice(start, start + PAIR_CHUNK)
        sim[chunk] = np.einsum("ij,ij->i", q_emb[qi[chunk]], p_emb[pi[chunk]])
    pairs = examples[["query_id", "product_id", "split"]].assign(**{f"{args.name}_sim": sim})
    Path(args.features_dir).mkdir(parents=True, exist_ok=True)
    pairs.drop(columns="split").to_parquet(Path(args.features_dir) / f"{args.name}_pairs.parquet", index=False)

    rerank_run = pairs.loc[pairs["split"] == args.split, ["query_id", "product_id"]].assign(
        score=sim[(pairs["split"] == args.split).to_numpy()]
    )
    summary, _ = evaluate(rerank_run, qrels)
    log_result(args.name, "rerank", args.split, summary, args.results)
    print(f"{args.name} rerank", summary)


if __name__ == "__main__":
    main()
