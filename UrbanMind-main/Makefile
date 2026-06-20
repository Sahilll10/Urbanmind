.PHONY: install pipeline graph train test lint

install:
	pip install -e ".[dev]"

pipeline:
	python scripts/run_feature_pipeline.py --config configs/feature_pipeline.yaml

graph:
	python scripts/run_graph_pipeline.py --config configs/graph.yaml

train:
	python scripts/train_st_gat.py --config configs/graph.yaml

test:
	pytest tests/unit -q

lint:
	ruff check src tests
