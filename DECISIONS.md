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

## Teacher settings and dev tuning (Phase 2, 2026-11-23)

- **Teacher sampling:** Sonnet 5.5 rejects non-default `temperature`, so the
  teacher runs at API-default sampling rather than temperature 0. Its runs are
  not bit-for-bit repeatable; every raw output is saved in `results/predictions/`.
  The small models still decode greedily.
- **Teacher thinking:** off (`thinking: {type: "between_tools"}`), for cost and
  to match how Phase 3 training data is generated.
- **Dev-only tuning** (prompt `v1` → `v2`), test set untouched:
  - Data: CPU-mode counters now sum to exactly one CPU-second per second
    (`sum_over: mode`), and a restarted counter keeps the work done since the
    restart within that scrape. Both match real exporters; before, a correct
    `idle / total` formula disagreed with `avg(rate(idle))` and scored wrong.
  - Conventions: clarified "per X" when series are already one per X, "which/any
    X with a condition", "error rate", and "<event> rate".
  - Teacher dev accuracy: 85.0% (v1) → 88.3% (v1 answers, corrected data) → 93.3% (v2).
- **Local small-model runs:** not practical on the 8 GB M3 (torch's MPS backend
  crashes on macOS 14; CPU is too slow). All small-model runs use the Colab notebook.

## Training data generation (Phase 3, 2026-11-24)

- **Volume:** 716 teacher requests × 10 examples = 7,154 raw examples (pilot 16
  requests at standard price; 700 via the Message Batches API with prompt
  caching). Plan target was 8–10k raw; sized to the $5 API budget. Total API
  spend after Phase 3: see `results/api_spend.log`.
- **Teacher settings for generation:** `claude-sonnet-5-5`, thinking off,
  API-default sampling, structured JSON output.
- **Optional self-consistency filter skipped** (it would roughly double the cost).
- **Strict non-trivial filter kept:** `absent()` alerts on series that always
  exist return empty everywhere and can't be verified, so they're dropped.
  `absent_or` coverage is lower as a result.
- **Decontamination is filter-only.** Test skeletons were never used to steer
  generation. Consequence: the standard `histogram_quantile` forms are test
  skeletons, so only 62 `histogram_quantile` training examples survive.
- **Result:** 4,452 filtered examples (pools A and B; B uses all of them, short
  of the planned 5k) and 5,312 unfiltered (pool C). Details in `results/data_funnel.md`.
- **Known data issue:** the `nested_agg` pattern wording led to 80 examples
  (1.8%) using `max(...)` where the "highest → topk" convention implies
  `topk(1, ...)`. Kept and documented; checked in Phase 5 error analysis.
