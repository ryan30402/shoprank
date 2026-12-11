RAW ?= data/esci-data/shopping_queries_dataset
DATA ?= data/processed

.PHONY: setup test toy data baseline ltr serving-data docker

setup:
	pip install -e ".[dev]"

test:
	pytest -q

# Whole phase-1 pipeline on synthetic data, a few seconds, no download needed.
toy:
	python scripts/make_toy_esci.py --out-dir data/toy_raw
	python scripts/prepare_data.py --raw-dir data/toy_raw --out-dir data/toy
	python scripts/bm25_baseline.py --data-dir data/toy --runs-dir runs/toy --results results/toy_results.csv
	python scripts/hybrid.py --run-a runs/toy/bm25_title_dev.parquet --run-b runs/toy/bm25_full_dev.parquet --data-dir data/toy --results results/toy_results.csv
	python scripts/train_ltr.py --data-dir data/toy --model-out models/toy_lambdamart.txt --runs-dir runs/toy --results results/toy_results.csv

data:
	python scripts/prepare_data.py --raw-dir $(RAW) --out-dir $(DATA)

baseline:
	python scripts/bm25_baseline.py --data-dir $(DATA)

ltr:
	python scripts/train_ltr.py --data-dir $(DATA)

# Small product file for the demo container.
serving-data:
	python scripts/make_serving_data.py --data-dir $(DATA) --out-dir data/serving

docker: serving-data
	mkdir -p models/registry
	docker build -t shoprank .
