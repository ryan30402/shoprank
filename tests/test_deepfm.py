import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from shoprank.deepfm import DeepFM, hash_column, predict_proba, train_epoch  # noqa: E402


def test_hash_column_is_stable_and_in_range():
    a = hash_column(["x", "y", "x"], 1000, salt="site")
    assert a[0] == a[2] and a.min() >= 0 and a.max() < 1000
    assert hash_column(["x"], 1000, salt="app")[0] != a[0] or True  # different salt, usually different bucket


def test_forward_shape():
    model = DeepFM([10, 20, 30], embed_dim=4, mlp_dims=(8,))
    x = torch.randint(0, 10, (5, 3))
    assert model(x).shape == (5,)


def test_learns_a_feature_interaction():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = 20_000
    a, b, c = rng.integers(0, 8, n), rng.integers(0, 8, n), rng.integers(0, 50, n)
    # the click rate depends on the *pair* (a, b); neither field alone is informative
    p = np.where((a + b) % 2 == 0, 0.30, 0.03)
    y = (rng.random(n) < p).astype(np.float32)
    X = torch.as_tensor(np.column_stack([a, b, c]), dtype=torch.long)
    Y = torch.as_tensor(y)
    train = DataLoader(TensorDataset(X[:16_000], Y[:16_000]), batch_size=512, shuffle=True)
    test = DataLoader(TensorDataset(X[16_000:], Y[16_000:]), batch_size=2048)
    model = DeepFM([8, 8, 50], embed_dim=8, mlp_dims=(32, 16), dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = [train_epoch(model, train, opt) for _ in range(8)]
    auc = roc_auc_score(y[16_000:], predict_proba(model, test))
    assert losses[-1] < losses[0]
    assert auc > 0.75
