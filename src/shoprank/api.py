"""Minimal search API: BM25 retrieval with per-stage timings, request metrics and model version.

    pip install -e ".[serve]"
    SHOPRANK_DATA=data/processed uvicorn shoprank.api:app --reload
    curl "http://127.0.0.1:8000/search?q=wireless+headphones&k=5"
    curl "http://127.0.0.1:8000/metrics"

This is the skeleton for task 32. Add the reranker, the ad auction and the
blending step as further stages, each with its own timing entry.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, Request

from .bm25 import BM25Index
from .registry import latest_version

log = logging.getLogger("shoprank.api")
STATE: dict = {}
# Rolling window of recent /search latencies in milliseconds (in memory, per process).
LATENCIES: deque = deque(maxlen=5000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load data and build indexes once at startup, never per request.
    data = Path(os.environ.get("SHOPRANK_DATA", "data/processed"))
    products = pd.read_parquet(data / "products.parquet")
    STATE["titles"] = dict(zip(products["product_id"], products["product_title"]))
    STATE["bm25"] = BM25Index(products["text"], products["product_id"])
    STATE["model"] = latest_version(os.environ.get("SHOPRANK_REGISTRY", "models/registry"))
    yield
    STATE.clear()
    LATENCIES.clear()


app = FastAPI(title="ShopRank", lifespan=lifespan)


@app.middleware("http")
async def record_request(request: Request, call_next):
    """Time every request, expose it as a header and write one JSON log line to stdout."""
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-Ms"] = f"{ms:.2f}"
    if request.url.path == "/search":
        LATENCIES.append(ms)
    log.info(json.dumps({"path": request.url.path, "status": response.status_code, "ms": round(ms, 2)}))
    return response


@app.get("/health")
def health():
    model = STATE.get("model")
    return {"status": "ok", "products": len(STATE.get("titles", {})),
            "model_version": model["version"] if model else None}


@app.get("/metrics")
def metrics():
    """Latency percentiles of recent /search requests."""
    if not LATENCIES:
        return {"search_requests": 0}
    p50, p95, p99 = np.percentile(np.asarray(LATENCIES), [50, 95, 99])
    return {"search_requests": len(LATENCIES), "p50_ms": round(float(p50), 2),
            "p95_ms": round(float(p95), 2), "p99_ms": round(float(p99), 2)}


@app.get("/search")
def search(q: str = Query(..., min_length=1), k: int = Query(10, ge=1, le=100)):
    timings = {}

    t0 = time.perf_counter()
    ids, scores = STATE["bm25"].search([q], k=k)
    timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # TODO(task 32): rerank with LambdaMART, run the ad auction, blend sponsored results.
    organic = [
        {"product_id": pid, "title": STATE["titles"].get(pid), "score": float(s), "sponsored": False}
        for pid, s in zip(ids[0], scores[0])
    ]
    timings["total_ms"] = round(sum(timings.values()), 2)
    return {"query": q, "results": organic, "timings": timings}
