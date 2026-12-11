"""Train a LambdaMART reranker on the judged candidates and evaluate it.

    python scripts/train_ltr.py --data-dir data/processed --eval-split dev
    # with model scores as extra features (two-tower similarity, cross-encoder score):
    python scripts/train_ltr.py --extra-features features/two_tower_ft_pairs.parquet --name lambdamart_dense
    # stacking on a cross-encoder trained on the even-query half of train:
    python scripts/train_ltr.py --extra-features features/cross_encoder_scores.parquet --train-part b --name stack
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from shoprank.bm25 import BM25Index
from shoprank.features import FEATURE_NAMES, build_features, join_extra_features
from shoprank.ltr import train_lambdamart
from shoprank.metrics import evaluate
from shoprank.results import log_result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--eval-split", default="dev")
    ap.add_argument("--extra-features", nargs="*", default=[], help="parquet files keyed by query_id, product_id")
    ap.add_argument("--train-part", choices=["all", "b"], default="all",
                    help="'b' trains only on odd query ids, the half a cross-encoder trained with --train-part a never saw")
    ap.add_argument("--model-out", default="models/lambdamart.txt")
    ap.add_argument("--name", default="lambdamart")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--results", default="results/results.csv")
    args = ap.parse_args()

    data = Path(args.data_dir)
    examples = pd.read_parquet(data / "examples.parquet")
    products = pd.read_parquet(data / "products.parquet")
    pairs = examples.merge(products[["product_id", "product_title", "product_brand"]], on="product_id", how="left")
    pairs = pairs.sort_values(["split", "query_id"], kind="stable").reset_index(drop=True)

    bm25_title = BM25Index(products["product_title"].fillna(""), products["product_id"])
    bm25_full = BM25Index(products["text"], products["product_id"])
    feats = build_features(pairs, bm25_title, bm25_full)
    feats, extra_names = join_extra_features(pairs, feats, args.extra_features)
    names = FEATURE_NAMES + extra_names

    def part(mask):
        return feats[mask][names], pairs.loc[mask, "grade"], pairs.loc[mask, "query_id"]

    train_mask = pairs["split"] == "train"
    if args.train_part == "b":
        train_mask &= pairs["query_id"] % 2 == 1
    X_tr, y_tr, q_tr = part(train_mask)
    # Early stopping always uses dev, even when reporting on test.
    X_va, y_va, q_va = part(pairs["split"] == "dev")
    model = train_lambdamart(X_tr, y_tr, q_tr, X_va, y_va, q_va)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    model.save_model(args.model_out)

    m = pairs["split"] == args.eval_split
    run = pairs.loc[m, ["query_id", "product_id"]].assign(score=model.predict(feats[m][names]))
    Path(args.runs_dir).mkdir(parents=True, exist_ok=True)
    run.to_parquet(Path(args.runs_dir) / f"{args.name}_{args.eval_split}_rerank.parquet", index=False)
    summary, per_query = evaluate(run, pairs.loc[m, ["query_id", "product_id", "gain"]])
    log_result(args.name, "rerank", args.eval_split, summary, args.results)
    per_query.to_parquet(Path(args.results).parent / f"{args.name}_{args.eval_split}_per_query.parquet", index=False)
    print(args.name, summary, "best_iteration", model.best_iteration)

    gain = pd.Series(model.feature_importance(importance_type="gain"), index=names)
    print((gain / gain.sum()).round(3).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
