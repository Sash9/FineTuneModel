.PHONY: setup prometheus data test

setup: prometheus
	uv sync

prometheus:
	bash scripts/install_prometheus.sh

data:
	uv run python -m verifier.datagen

test:
	uv run pytest -q
