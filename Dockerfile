# Demo API image. Build after `python scripts/make_serving_data.py`:
#   docker build -t shoprank .
#   docker run --rm -p 8080:8080 shoprank
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

# Serving data and registered models (run `mkdir -p models/registry` if you have none yet).
COPY data/serving ./data/serving
COPY models/registry ./models/registry

ENV SHOPRANK_DATA=/app/data/serving \
    SHOPRANK_REGISTRY=/app/models/registry \
    PORT=8080
EXPOSE 8080

# Cloud Run passes the port to listen on in $PORT.
CMD ["sh", "-c", "uvicorn shoprank.api:app --host 0.0.0.0 --port ${PORT} --log-level info"]
