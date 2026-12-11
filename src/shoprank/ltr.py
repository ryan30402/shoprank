"""Learning to rank with LightGBM LambdaMART."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .data import LABEL_GAIN

DEFAULT_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "label_gain": LABEL_GAIN,  # gain of grade 0..3 = I, C, S, E
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.9,
    "verbose": -1,
}


def group_sizes(query_ids) -> np.ndarray:
    """Sizes of consecutive query groups. Rows must already be sorted by query."""
    q = np.asarray(query_ids)
    change = np.flatnonzero(q[1:] != q[:-1]) + 1
    bounds = np.concatenate([[0], change, [len(q)]])
    return np.diff(bounds)


def train_lambdamart(
    X_train, y_train, qid_train,
    X_valid=None, y_valid=None, qid_valid=None,
    weight_train=None, params=None, num_boost_round: int = 2000, early_stopping_rounds: int = 50,
):
    """Train a LambdaMART ranker.

    y_* are integer grades (see data.ESCI_GRADE). Rows of each set must be
    grouped by query (all rows of a query contiguous).
    weight_train: optional per-row weights (used for IPS debiasing).
    """
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    dtrain = lgb.Dataset(X_train, label=y_train, group=group_sizes(qid_train), weight=weight_train)
    valid_sets, callbacks = [], [lgb.log_evaluation(period=0)]
    if X_valid is not None:
        valid_sets = [lgb.Dataset(X_valid, label=y_valid, group=group_sizes(qid_valid), reference=dtrain)]
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
    else:
        num_boost_round = min(num_boost_round, 300)
    return lgb.train(p, dtrain, num_boost_round=num_boost_round, valid_sets=valid_sets, callbacks=callbacks)
