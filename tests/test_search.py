import numpy as np
import pandas as pd
import pytest

from shoprank.bm25 import BM25Index
from shoprank.data import ESCI_GRADE, LABEL_GAIN, add_dev_split
from shoprank.fusion import rrf
from shoprank.ltr import group_sizes, train_lambdamart
from shoprank.metrics import dcg, evaluate, mrr_at_k, ndcg, recall_at_k


def test_dcg_and_ndcg_hand_example():
    # ranked gains 0.1, 1.0, 0.0 -> 0.1/log2(2) + 1.0/log2(3) + 0
    assert dcg([0.1, 1.0, 0.0]) == pytest.approx(0.1 + 1.0 / np.log2(3))
    ideal = 1.0 + 0.1 / np.log2(3)
    assert ndcg([0.1, 1.0, 0.0], [1.0, 0.1, 0.0]) == pytest.approx((0.1 + 1.0 / np.log2(3)) / ideal)
    assert ndcg([1.0, 0.1, 0.0], [0.0, 0.1, 1.0]) == pytest.approx(1.0)
    assert ndcg([0.0, 0.0], [0.0, 0.0]) == 0.0


def test_ndcg_cutoff_ignores_items_below_k():
    assert ndcg([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], k=2) == 0.0
    assert ndcg([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], k=3) == pytest.approx(1.0 / np.log2(4))


def test_recall_and_mrr():
    assert recall_at_k([1.0, 0.1, 1.0, 0.0], [1.0, 1.0, 1.0, 0.1], k=2) == pytest.approx(1 / 3)
    assert np.isnan(recall_at_k([0.1], [0.1, 0.0], k=10))
    assert mrr_at_k([0.1, 0.0, 1.0], k=10) == pytest.approx(1 / 3)
    assert mrr_at_k([0.1, 0.0], k=10) == 0.0


def test_evaluate_handles_unjudged_and_missing_queries():
    qrels = pd.DataFrame(
        {"query_id": [1, 1, 2, 2], "product_id": ["a", "b", "c", "d"], "gain": [1.0, 0.0, 1.0, 0.1]}
    )
    # query 1: an unjudged item "zzz" is ranked first, then the exact match. query 2: not returned at all.
    run = pd.DataFrame({"query_id": [1, 1], "product_id": ["zzz", "a"], "score": [9.0, 5.0]})
    summary, per_query = evaluate(run, qrels, ndcg_k=10, recall_k=100)
    q1 = per_query.set_index("query_id").loc[1]
    assert q1["ndcg@10"] == pytest.approx(1.0 / np.log2(3))
    assert per_query.set_index("query_id").loc[2, "ndcg@10"] == 0.0
    assert summary["n_queries"] == 2
    assert summary["recall@100"] == pytest.approx(0.5)


def test_ties_are_not_broken_by_input_order():
    n_q, per_q = 400, 10
    gains = np.tile([1.0] * 3 + [0.0] * 7, n_q)  # relevant items listed first in the input
    qrels = pd.DataFrame({"query_id": np.repeat(np.arange(n_q), per_q), "product_id": np.arange(n_q * per_q), "gain": gains})
    constant = qrels.assign(score=0.5)
    best_first, _ = evaluate(constant, qrels)
    worst_first, _ = evaluate(constant.iloc[::-1], qrels)
    rng = np.random.default_rng(0)
    random_, _ = evaluate(qrels.assign(score=rng.random(len(qrels))), qrels)
    assert best_first["ndcg@10"] < 0.75  # a constant scorer must not get credit for the input order
    assert abs(best_first["ndcg@10"] - worst_first["ndcg@10"]) < 0.05
    assert abs(best_first["ndcg@10"] - random_["ndcg@10"]) < 0.05


def test_dev_split_is_by_query():
    ex = pd.DataFrame(
        {"query_id": np.repeat(np.arange(100), 5), "split": ["train"] * 400 + ["test"] * 100}
    )
    out = add_dev_split(ex, dev_frac=0.25, seed=1)
    assert out.groupby("query_id")["split"].nunique().max() == 1
    assert out.loc[out["split"] == "dev", "query_id"].nunique() == 20
    assert (out.loc[out["query_id"] >= 80, "split"] == "test").all()


def test_bm25_search_and_pair_scores_agree():
    texts = ["red running shoes", "blue leather wallet", "waterproof running jacket", "kids red shoes"]
    index = BM25Index(texts, ["p0", "p1", "p2", "p3"])
    ids, scores = index.search(["red shoes"], k=4)
    assert set(ids[0][:2]) == {"p0", "p3"}
    pair = index.score_pairs("red shoes", ["p3", "p1", "p0"])
    by_id = dict(zip(ids[0], scores[0]))
    assert pair[0] == pytest.approx(by_id["p3"], rel=1e-5)
    assert pair[1] == pytest.approx(0.0, abs=1e-6)
    assert index.score_pairs("zzzz", ["p0"])[0] == 0.0
    assert index.search(["red shoes"], k=50)[0].shape == (1, 4)  # k is capped at corpus size


def test_rrf_prefers_items_ranked_well_in_both_lists():
    fused = rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
    order = [d for d, _ in fused]
    assert order[0] == "a"
    assert set(order) == {"a", "b", "c", "d"}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert len(rrf([["a", "b"], ["b"]], top_n=1)) == 1


def test_group_sizes():
    assert group_sizes([7, 7, 7, 3, 3, 9]).tolist() == [3, 2, 1]


def test_lambdamart_learns_with_fractional_label_gain():
    rng = np.random.default_rng(0)
    n_q, per_q = 300, 12
    qid = np.repeat(np.arange(n_q), per_q)
    grade = rng.integers(0, 4, size=n_q * per_q)
    X = np.column_stack([grade + rng.normal(0, 0.7, grade.size), rng.normal(size=grade.size)])
    tr, va = qid < 200, qid >= 200
    model = train_lambdamart(X[tr], grade[tr], qid[tr], X[va], grade[va], qid[va], params={"min_data_in_leaf": 5})
    gain = np.asarray(LABEL_GAIN)[grade[va]]
    qrels = pd.DataFrame({"query_id": qid[va], "product_id": np.arange(va.sum()), "gain": gain})
    learned, _ = evaluate(qrels.assign(score=model.predict(X[va])), qrels)
    random_, _ = evaluate(qrels.assign(score=rng.random(va.sum())), qrels)
    assert learned["ndcg@10"] > random_["ndcg@10"] + 0.15
    assert ESCI_GRADE == {"I": 0, "C": 1, "S": 2, "E": 3}
