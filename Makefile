.PHONY: setup prometheus test

setup: prometheus
	uv sync

prometheus:
	bash scripts/install_prometheus.sh

test:
	uv run pytest -q
