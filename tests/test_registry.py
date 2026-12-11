import pandas as pd
import pytest

from shoprank.registry import check_gate, latest_version, register_model


def _results(tmp_path, rows):
    path = tmp_path / "results.csv"
    pd.DataFrame(rows, columns=["model", "setting", "split", "ndcg@10"]).to_csv(path, index=False)
    return path


def test_gate_uses_latest_rows_and_min_gain(tmp_path):
    path = _results(tmp_path, [
        ("bm25_full", "rerank", "dev", 0.60),
        ("lambdamart", "rerank", "dev", 0.55),   # an older, worse run
        ("lambdamart", "rerank", "dev", 0.66),   # the latest run is the one that counts
        ("lambdamart", "rerank", "test", 0.10),  # other splits are ignored
    ])
    gate = check_gate(path, "lambdamart", "bm25_full")
    assert gate["passed"] and gate["gain"] == pytest.approx(0.06)
    assert not check_gate(path, "lambdamart", "bm25_full", min_gain=0.10)["passed"]
    with pytest.raises(ValueError):
        check_gate(path, "never_trained", "bm25_full")


def test_register_and_latest_version(tmp_path):
    assert latest_version(tmp_path / "registry") is None
    model = tmp_path / "lambdamart.txt"
    model.write_text("tree")
    register_model(model, tmp_path / "registry", {"ndcg@10": 0.6}, version="20260101-000000")
    newer = register_model(model, tmp_path / "registry", {"ndcg@10": 0.7}, version="20260102-000000")
    meta = latest_version(tmp_path / "registry")
    assert meta["version"] == "20260102-000000" and meta["metrics"]["ndcg@10"] == 0.7
    assert (newer / "lambdamart.txt").read_text() == "tree"
    with pytest.raises(FileExistsError):  # a version is never overwritten
        register_model(model, tmp_path / "registry", version="20260102-000000")
