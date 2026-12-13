"""Fine-tune a cross-encoder reranker on (query, product text) pairs and score the judged candidates.

    python scripts/finetune_cross_encoder.py --out models/cross_encoder
    # read title + brand + bullet points instead of the title alone
    python scripts/finetune_cross_encoder.py --text-col text --max-length 256 --out models/cross_encoder_text
    # for stacking: train on the even-query half, so LambdaMART can train on the unseen odd half
    python scripts/finetune_cross_encoder.py --train-part a --out models/cross_encoder_a

Writes features/<name>_scores.parquet with a score for every judged pair the model
did not train on (the other train half if --train-part a, plus dev and test).
Needs a GPU for the real dataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import transformers
from datasets import Dataset
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

from shoprank.metrics import evaluate
from shoprank.results import log_result


# Transformers v5 renamed the warmup-as-a-fraction argument.
WARMUP = {"warmup_steps": 0.1} if int(transformers.__version__.split(".")[0]) >= 5 else {"warmup_ratio": 0.1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    ap.add_argument("--out", default="models/cross_encoder")
    ap.add_argument("--name", default="cross_encoder")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--train-part", choices=["all", "a"], default="all", help="'a' trains only on even query ids")
    ap.add_argument("--eval-split", default="dev")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--text-col", default="product_title",
                    help="product column the model reads; 'text' is title + brand + bullet points")
    ap.add_argument("--max-length", type=int, default=128, help="token budget for query + product text")
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = Path(args.data_dir)
    examples = pd.read_parquet(data / "examples.parquet")
    products = pd.read_parquet(data / "products.parquet", columns=["product_id", args.text_col])
    products = products.rename(columns={args.text_col: "product_text"})
    pairs = examples.merge(products, on="product_id", how="left")
    pairs["product_text"] = pairs["product_text"].fillna("")
    del products

    seen = pairs["split"] == "train"
    if args.train_part == "a":
        seen &= pairs["query_id"] % 2 == 0
    train = pairs[seen]
    # The gain (1.0 / 0.1 / 0.01 / 0.0) is the soft label, as in the official baseline.
    dataset = Dataset.from_dict(
        {"query": train["query"].tolist(), "text": train["product_text"].tolist(), "label": train["gain"].astype(float).tolist()}
    )
    print(f"training pairs: {len(dataset):,}")

    model = CrossEncoder(args.base_model, num_labels=1, max_length=args.max_length)
    loss = BinaryCrossEntropyLoss(model)
    train_args = CrossEncoderTrainingArguments(
        output_dir=f"{args.out}_checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        **WARMUP,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
    )
    CrossEncoderTrainer(model=model, args=train_args, train_dataset=dataset, loss=loss).train()
    model.save_pretrained(args.out)

    # Score only pairs the model never trained on.
    unseen = pairs[~seen]
    scores = model.predict(
        list(zip(unseen["query"], unseen["product_text"])), batch_size=128, show_progress_bar=True
    )
    scored = unseen[["query_id", "product_id", "split", "gain"]].assign(**{f"{args.name}_score": scores})
    Path(args.features_dir).mkdir(parents=True, exist_ok=True)
    scored.drop(columns=["split", "gain"]).to_parquet(Path(args.features_dir) / f"{args.name}_scores.parquet", index=False)

    ev = scored[scored["split"] == args.eval_split]
    run = ev[["query_id", "product_id"]].assign(score=ev[f"{args.name}_score"].to_numpy())
    summary, _ = evaluate(run, ev[["query_id", "product_id", "gain"]])
    log_result(args.name, "rerank", args.eval_split, summary, args.results)
    print(args.name, summary)


if __name__ == "__main__":
    main()
