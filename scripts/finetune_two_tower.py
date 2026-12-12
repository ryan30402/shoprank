"""Fine-tune a bi-encoder on ESCI with in-batch negatives, optionally plus hard negatives.

    python scripts/finetune_two_tower.py --out models/two_tower_inbatch
    python scripts/finetune_two_tower.py --hard-negatives --out models/two_tower_hard

Needs a GPU for the real dataset (a free Colab T4 is enough for MiniLM-sized models).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments

try:  # sentence-transformers >= 5
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers
except ImportError:  # older releases
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

# Transformers v5 renamed the warmup-as-a-fraction argument.
WARMUP = {"warmup_steps": 0.1} if int(transformers.__version__.split(".")[0]) >= 5 else {"warmup_ratio": 0.1}


def build_dataset(examples: pd.DataFrame, products: pd.DataFrame, positives: str, hard_negatives: bool, seed: int) -> Dataset:
    train = examples[examples["split"] == "train"].merge(
        products[["product_id", "product_title"]], on="product_id", how="left"
    )
    train = train[train["product_title"].notna()]
    pos = train[train["esci_label"].isin(list(positives))]
    data = {"anchor": pos["query"].tolist(), "positive": pos["product_title"].tolist()}
    if hard_negatives:
        rng = np.random.default_rng(seed)
        # Judged Irrelevant / Complement items of the same query: close to the query, yet wrong.
        pools = train[train["esci_label"].isin(["I", "C"])].groupby("query_id")["product_title"].apply(list).to_dict()
        all_titles = products["product_title"].dropna().to_numpy()
        negs = []
        for qid in pos["query_id"]:
            pool = pools.get(qid)
            negs.append(pool[rng.integers(len(pool))] if pool else all_titles[rng.integers(len(all_titles))])
        data["negative"] = negs
    # Column order matters: (anchor, positive[, negative]).
    return Dataset.from_dict(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", default="models/two_tower")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--positives", default="E", help="labels treated as positives, e.g. E or ES")
    ap.add_argument("--hard-negatives", action="store_true")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-seq-length", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = Path(args.data_dir)
    examples = pd.read_parquet(data / "examples.parquet")
    products = pd.read_parquet(data / "products.parquet", columns=["product_id", "product_title"])
    dataset = build_dataset(examples, products, args.positives, args.hard_negatives, args.seed)
    print(f"training pairs: {len(dataset):,}  columns: {dataset.column_names}")

    model = SentenceTransformer(args.base_model)
    model.max_seq_length = args.max_seq_length
    # Every other positive in the batch acts as a negative for this query.
    loss = MultipleNegativesRankingLoss(model)

    train_args = SentenceTransformerTrainingArguments(
        output_dir=f"{args.out}_checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        **WARMUP,
        fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # a duplicate in the batch would be a false negative
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
    )
    trainer = SentenceTransformerTrainer(model=model, args=train_args, train_dataset=dataset, loss=loss)
    trainer.train()
    model.save_pretrained(args.out)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
