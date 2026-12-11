"""Promotion gate: register the new model only if it beats the baseline on dev.

    python scripts/promote.py --candidate lambdamart --baseline bm25_full

Exits with a non-zero status when the gate fails, so a scheduler marks the step failed
and the previously registered version keeps serving.
"""
from __future__ import annotations

import argparse
import sys

from shoprank.registry import check_gate, register_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="lambdamart")
    ap.add_argument("--baseline", default="bm25_full")
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--model", default="models/lambdamart.txt")
    ap.add_argument("--registry", default="models/registry")
    ap.add_argument("--results", default="results/results.csv")
    args = ap.parse_args()

    gate = check_gate(args.results, args.candidate, args.baseline, metric=args.metric, min_gain=args.min_gain)
    print("gate:", gate)
    if not gate["passed"]:
        print(f"not promoted: {args.candidate} did not beat {args.baseline} by {args.min_gain}", file=sys.stderr)
        sys.exit(1)
    print("registered:", register_model(args.model, args.registry, metrics=gate))


if __name__ == "__main__":
    main()
