"""Rank fusion."""
from __future__ import annotations

from collections import defaultdict


def rrf(rankings, k: int = 60, top_n: int | None = None):
    """Reciprocal Rank Fusion of several ranked id lists for one query.

    score(d) = sum over lists of 1 / (k + rank_of_d_in_that_list), rank starting at 1.
    Only ranks are used, so lists whose raw scores live on different scales
    (BM25 vs cosine similarity) can be combined without normalisation.
    Returns [(doc_id, score), ...] sorted by fused score.
    """
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return fused[:top_n] if top_n else fused
