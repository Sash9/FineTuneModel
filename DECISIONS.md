# Phase 0 decisions

Settled on 2026-11-21. Any change here must be noted with a date and reason.

| Decision | Choice | Notes |
|---|---|---|
| Small model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 3B variant (`Qwen2.5-Coder-3B-Instruct`) only if budget remains after runs A–C. |
| Teacher model | `claude-sonnet-5-5` (Anthropic API) | Temperature 0 for baseline eval. Generation temperature is set in `generate/` and logged per run. Run date recorded in `results/`. |
| Verifier backend | Local Prometheus over HTTP API, backfilled via `promtool tsdb create-blocks-from openmetrics` | `promtool test rules` used as an independent cross-check of gold queries. |
| Prometheus version | `v3.15.1` (released 2026-10-21) | Installed by `scripts/install_prometheus.sh`, SHA256-verified. Latest stable patch release at decision time. |
| Training stack | Unsloth + QLoRA (4-bit) on a free T4/L4 | TRL `SFTTrainer` as fallback. |
| Inference for eval | HF `generate`, greedy (temperature 0) for every model | vLLM allowed if it gives identical greedy outputs on dev. |
| Python | 3.11, managed with `uv` | Matches Colab/Kaggle images closely enough for Unsloth. |

## Seeds

A single global seed, `20261121`, is the default for data generation, splits,
sampling and training. Scripts accept `--seed` to override, and the seed used is
written to every output file's metadata.

## Test/dev split (Phase 1, 2026-11-23)

- **Held-out schemas:** `cdn_edge` and `batch_scheduler`. All their questions
  are in the test set (`axis: unseen_schema`), and Phase 3 must not generate
  training data for them. Accuracy is reported separately for in-schema and
  unseen-schema items.
- The split assigns whole skeleton groups to one side; see `data/SPLIT.md`.
- Before sealing, item `batch-013` was replaced: its `topk(2)` over integer run
  counts tied at one evaluation time, so the gold answer was ambiguous (caught
  by the promtool cross-check). The checker now rejects `topk`/`bottomk` ties.
