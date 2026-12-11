import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from shoprank.registry import register_model  # noqa: E402


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    products = pd.DataFrame(
        {
            "product_id": ["p0", "p1", "p2"],
            "product_title": ["red running shoes", "blue leather wallet", "kids red shoes"],
            "text": ["red running shoes acme", "blue leather wallet globex", "kids red shoes acme"],
        }
    )
    products.to_parquet(tmp_path / "products.parquet", index=False)
    monkeypatch.setenv("SHOPRANK_DATA", str(tmp_path))
    monkeypatch.setenv("SHOPRANK_REGISTRY", str(tmp_path / "registry"))
    return tmp_path


def test_search_endpoint(data_dir):
    from shoprank.api import app

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "products": 3, "model_version": None}
        body = client.get("/search", params={"q": "red shoes", "k": 2}).json()
        assert {r["product_id"] for r in body["results"]} == {"p0", "p2"}
        assert body["timings"]["retrieval_ms"] >= 0
        assert client.get("/search", params={"q": ""}).status_code == 422


def test_metrics_and_model_version(data_dir):
    model_file = data_dir / "model.txt"
    model_file.write_text("dummy")
    register_model(model_file, data_dir / "registry", metrics={"ndcg@10": 0.5}, version="20260101-000000")
    from shoprank.api import app

    with TestClient(app) as client:
        assert client.get("/health").json()["model_version"] == "20260101-000000"
        assert client.get("/metrics").json() == {"search_requests": 0}
        for _ in range(5):
            r = client.get("/search", params={"q": "red shoes"})
            assert float(r.headers["X-Process-Time-Ms"]) >= 0
        m = client.get("/metrics").json()
        assert m["search_requests"] == 5 and m["p50_ms"] <= m["p99_ms"]
