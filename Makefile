.PHONY: setup prometheus data questions split phase1-check baseline-report test

setup: prometheus
	uv sync

prometheus:
	bash scripts/install_prometheus.sh

data:
	uv run python -m verifier.datagen

test:
	uv run pytest -q

questions:
	uv run python -m verifier.items -v

split:
	uv run python -m verifier.split

phase1-check:
	uv run python -m verifier.acceptance

baseline-report:
	uv run python -m eval.report baseline
