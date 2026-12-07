.PHONY: setup prometheus data questions split phase1-check baseline-report train-data phase3-check train-sets results test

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

results:
	uv run python -m eval.report baseline
	uv run python -m eval.report final
	uv run python -m eval.report followup
	uv run python -m eval.errors
	uv run python -m eval.cost_latency
	uv run python -m eval.readme

train-data:
	uv run python -m generate.filter

phase3-check:
	uv run python -m generate.acceptance

train-sets:
	uv run python -m train.make_sets
