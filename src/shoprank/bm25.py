"""BM25 lexical retrieval on top of the bm25s library."""
from __future__ import annotations

import bm25s
import numpy as np
import Stemmer


class BM25Index:
    """In-memory BM25 index over a list of texts.

    doc_ids[i] is the external id (product_id) of texts[i].
    """

    def __init__(self, texts, doc_ids, k1: float = 1.5, b: float = 0.75):
        self.doc_ids = np.asarray(doc_ids)
        self.pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(list(texts), stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.retriever = bm25s.BM25(k1=k1, b=b)
        self.retriever.index(tokens, show_progress=False)

    def _tokenize(self, queries):
        return bm25s.tokenize(list(queries), stopwords="en", stemmer=self.stemmer, show_progress=False)

    def search(self, queries, k: int = 100):
        """Top-k retrieval. Returns (ids [n_queries, k], scores [n_queries, k])."""
        k = min(k, len(self.doc_ids))
        idx, scores = self.retriever.retrieve(self._tokenize(queries), k=k, show_progress=False)
        return self.doc_ids[idx], scores

    def score_pairs(self, query: str, doc_ids) -> np.ndarray:
        """BM25 score of one query against specific documents (rerank setting, LTR features)."""
        q_tokens = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False)[0]
        if len(q_tokens) == 0:
            return np.zeros(len(doc_ids), dtype=float)
        all_scores = self.retriever.get_scores(q_tokens)
        positions = np.fromiter((self.pos[d] for d in doc_ids), dtype=np.int64, count=len(doc_ids))
        return np.asarray(all_scores)[positions].astype(float)
