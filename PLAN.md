# PLAN: Distill a PromQL query generator into a small open model

## Goal

Fine-tune a small open-weight model (1–4B parameters) to turn natural-language
monitoring questions into correct PromQL. Measure how close it gets to a much
larger teacher model, and at what cost and latency. Deliverables: a public
GitHub repo, a published LoRA adapter (or merged model) with a model card, and
results that the repo reproduces.

## Success criteria (reported whatever the outcome)

| Metric | Base small | Fine-tuned small (1k / 5k) | Teacher |
|---|---|---|---|
| Execution accuracy (95% CI) | | | |
| Syntax-valid rate (95% CI) | | | |
| Failure-type breakdown | | | |
| Cost per 1,000 queries | | | |
| Median latency (p50, plus p90) | | | |

- **CIs:** Wilson intervals for each proportion. Paired bootstrap (10k
  resamples) or McNemar for model-vs-model differences, because every model
  answers the same questions.
- **Expect wide intervals.** With n≈200 an accuracy near 70% has a CI of about
  ±6.5 pp. Small differences will not be significant, and the README says so.
- **Cost:** API models are priced as tokens × list price on the run date. Local
  models are priced as GPU $/hr × wall-clock time / queries, with the hardware
  named. Prices and dates go in `results/`.

## Hard constraints

1. **The test set is sealed.** It is never used for training, prompt tuning,
   filtering thresholds, or choosing checkpoints. A separate **dev set** covers
   all of those. The test set is scored only at the Phase 2 baseline and the
   Phase 5 final evaluation, and each scoring run is logged in
   `results/test_runs.log`.
2. **Compute budget:** free Colab/Kaggle GPU, or under $30 of rented GPU in
   total. Spend is tracked in `results/compute_log.md`.
3. **No unreproduced claims.** Every number in the README comes from a script
   in the repo writing to `results/`. The README table is generated from those
   files, not typed by hand.

## Working style

- Build one phase at a time. Each phase ends with its acceptance check and
  `pytest`.
- **If an acceptance check fails, stop and report.** Don't lower the bar or work
  around it.
- Fix all randomness with seeds: data generation, splits, sampling, training.
- Commit at the end of each phase and tag it (`phase-1`, `phase-2`, …).

---

## Phase 0: Decisions to settle before writing code

| Decision | Default proposal | Notes |
|---|---|---|
| Small model | Qwen2.5-Coder-1.5B-Instruct, with a 3B variant if budget allows | Code-tuned models usually start with better PromQL. Llama-3.2-3B-Instruct as an alternative. |
| Teacher model | One strong API model, pinned by exact model ID | Record the ID, temperature, and date. The teacher generates data and is also a baseline. |
| Verifier backend | Local Prometheus, backfilled from generated data, queried over the HTTP API | See Phase 1.2. promtool is the cross-check. |
| Prometheus version | Pin an exact release, e.g. `v2.x`/`v3.x` | PromQL semantics change between majors. |
| Training stack | Unsloth with QLoRA (4-bit) on a T4 or L4 | TRL SFTTrainer as fallback. |
| Inference for eval | vLLM, or HF `generate` with greedy decoding | Greedy (temperature 0) for every model, for comparable results. |

---

## Phase 1: Task definition and verifier (the most important phase)

### 1.1 Synthetic metric schemas (8–12)

Define a few fake services (e.g. `checkout-api`, `auth-svc`, `payments-worker`,
`search-frontend`, a node exporter, a queue consumer). Across them, define 8–12
schemas covering:

- **Counters:** `http_requests_total{service,method,route,status}`,
  `jobs_processed_total`, `errors_total{type}`
- **Gauges:** `process_resident_memory_bytes`, `queue_depth`,
  `node_cpu_utilization`, `active_connections`
- **Histograms:** `http_request_duration_seconds_bucket{le,...}` with `_sum` and
  `_count`, plus one non-HTTP histogram such as job duration
- At least one **summary** or `_info` metric, so the model has to recognize
  metrics it should *not* use `rate` on or run `histogram_quantile` over.

Each schema lives in `data/schemas/*.yaml`: metric name, type, help text, label
names and value sets, unit. The schema text in the prompt is rendered from these
files.

### 1.2 Sample data generator

`verifier/datagen.py` produces deterministic, seeded series for each schema:

- Counters increase monotonically, with **at least one counter reset** so that
  `rate` vs `delta` mistakes show up.
- Histograms have consistent cumulative `le` buckets, including `+Inf`.
- Label values have uneven traffic so that `topk` and `by(...)` results are
  distinguishable.
- At least one series that **appears partway through the window** and one that
  goes stale, to exercise `absent`, `or`, and missing-data handling.
- Window: about 6 hours at a 15s scrape interval.

### 1.3 Verifier

Investigate both options and document the findings in `verifier/README.md`:

| | Local Prometheus + HTTP API | `promtool test rules` |
|---|---|---|
| How | Write OpenMetrics, run `promtool tsdb create-blocks-from openmetrics`, start Prometheus on the blocks, call `/api/v1/query` and `/api/v1/query_range` | YAML `input_series` plus `promql_expr_test` with `exp_samples` |
| Returns the actual result | Yes, as JSON | Only as text on failure (actual vs expected); must be parsed |
| Speed | Fast once running; one server handles thousands of queries | Starts a process per test file; slow at scale |
| Range queries | Yes | Instant evaluation only, at given `eval_time` |
| Parse errors | Returned as structured errors | Reported as test failure text |
| Good for | Main verifier for scoring and filtering | Independent cross-check of gold queries; CI-friendly |

**Plan:** Prometheus over HTTP is the main verifier. promtool re-checks every
gold query once, as a second implementation path.

**What counts as a correct answer:**

- Evaluate gold and candidate as **instant queries at K fixed timestamps**
  (e.g. K=5 across the window). Also run a range query when the question asks
  about a trend.
- Compare result **sets** keyed on the label set, ignoring `__name__` (whether
  it is kept depends on which functions run) and ignoring order, except for
  questions that explicitly ask for sorted or top-k output.
- Values must match within a relative tolerance (e.g. 1e-6, with a looser
  configurable tolerance for quantile interpolation). `NaN` only matches `NaN`.
- Scalar vs one-element vector: normalize, and record that the types differed.
- **Outcome categories** (used in all later analysis): `parse_error`,
  `exec_error`, `empty_result`, `wrong_labels` (series sets differ),
  `wrong_values` (same series, different numbers), `correct`.
- **Known limits, documented:** two queries that agree on this dataset can
  still differ on other data (false positives). Varied data across K timestamps
  reduces this risk but does not remove it. A semantically fine query that
  differs in label grouping is counted wrong, on purpose.

### 1.4 Hand-written test set (~200), plus dev set (~60)

- Write questions in natural phrasing, including a few vague or colloquial ones
  ("is checkout slow right now?").
- Difficulty tags: `selector`, `rate/increase`, `agg_by_label`,
  `histogram_quantile`, `ratio` (error rate, success ratio), `offset`
  (week-over-week), `subquery`, `topk/bottomk`, `absent/or`, `binary_op with
  on/ignoring/group_left`. Target at least 12 questions per tag.
- **Structure-based split:**
  - Normalize each gold query to a **structural skeleton**: parse it, replace
    metric names with `M`, label values with `V`, durations with `D`, and
    numbers with `N`, and keep functions, operators, aggregation clauses, and
    label *roles*.
  - Assign whole skeleton groups to either test or dev. No skeleton appears in
    both.
  - Fine-grained skeletons mean the test set holds out *specific compositions*
    (e.g. `histogram_quantile(N, sum by (le, V) (rate(M[D])))` vs the
    `by (le)` form), not entire concepts such as histograms. This keeps the
    split strict without making training impossible.
- **Optional second test axis:** hold out 2 schemas entirely, and report
  in-schema vs unseen-schema accuracy separately.
- Store as `data/test/test.jsonl` and `data/dev/dev.jsonl` with
  `{id, schema, question, gold, tags, skeleton_hash}`. The test file also gets a
  SHA256 checksum in `data/test/CHECKSUM`.

**Acceptance (stop if it fails):**

- [ ] Every gold query in test and dev parses, executes, and returns a
      non-trivial result on the sample data.
- [ ] The promtool cross-check agrees with the HTTP verifier on every gold query.
- [ ] Verifier unit tests: known-equivalent pairs (`sum by (a)` vs
      `sum without (others)`) score correct, and known-wrong pairs (missing
      `rate`, wrong `by` label, wrong quantile) score wrong in the expected
      category.
- [ ] No skeleton hash appears in both test and dev.

---

## Phase 2: Baselines

- Write one **fixed prompt template** (`eval/prompt.py`): rendered schema, the
  question, and an instruction to output a single PromQL query. Prompt wording
  is tuned **on dev only**, then frozen and hashed.
- Output parsing: strip code fences and take the first query-like line.
  Parsing rules are frozen with the prompt.
- Run the base small model and the teacher on **dev and test**. Log per item:
  raw output, parsed query, verifier outcome, input and output tokens, latency.
- Produce `results/baseline.json` and `results/baseline_table.md`.

**Acceptance:** the baseline table, with CIs and failure breakdown, is committed
**before any training run**. Git history must show this.

---

## Phase 3: Synthetic training data

### 3.1 Generation

- `generate/taxonomy.yaml` lists query patterns (the Phase 1.4 tags plus
  variations: multiple aggregation labels, nested aggregations, `clamp_min`
  division guards, `irate` vs `rate`, `_over_time` functions, `predict_linear`,
  comparison filters). Each pattern has a few phrasing styles (terse, verbose,
  question, imperative, on-call slang).
- Sample (schema × pattern × style × difficulty) combinations evenly and ask the
  teacher for a question and query for each. Target about 8–10k raw examples so
  roughly 5k survive filtering.
- Keep a per-pattern generation count so coverage is visible.

### 3.2 Filtering (each step logged)

1. Parses as PromQL.
2. Executes on the sample data without error.
3. Non-trivial result: non-empty, not all zero or NaN, and for range-style
   questions not constant.
4. Uses only metrics and labels that exist in its schema.
5. *(Optional)* **Self-consistency:** sample a second, independent teacher
   answer to the same question and keep the example only if the two results
   match under the verifier.

Filter thresholds are chosen by looking at **dev-set-like generated data**,
never the test set.

### 3.3 Decontamination

- **Exact:** drop examples whose normalized query or normalized question matches
  any test item.
- **Structural:** drop examples whose skeleton hash matches any test skeleton.
- **Near-duplicate questions:** MinHash or embedding similarity against test
  questions, with a threshold set on dev. Drop anything above it.
- Write `results/data_funnel.md` with counts after each step, both overall and
  per pattern.

**Acceptance:** zero test skeleton hashes in the training data. The funnel
table exists. A manual spot-check of 50 random kept examples finds fewer than 5
bad ones (noted in the funnel file).

---

## Phase 4: Fine-tuning

- QLoRA with Unsloth. Starting config: r=16, alpha=32, dropout 0.05, lr 2e-4,
  cosine schedule, 2–3 epochs, max sequence length about 1024. Use the same
  prompt template as eval, and compute loss on the completion only.
- Training runs (same seed and config, only the data changes):
  - **A:** 1k examples, filtered
  - **B:** 5k examples, filtered
  - **C (ablation):** 5k examples, **unfiltered** (parse and decontamination
    steps only), to isolate the value of execution filtering
  - If budget allows, run B again with a second seed to show variance.
- Checkpoints are chosen on the **dev set**.
- Log config, seed, git commit, data hash, loss curves, GPU type, and wall-clock
  time to `train/runs/<run_id>/`.

**Acceptance:** every run finishes within budget, its loss curve is saved, dev
accuracy is recorded, and the adapter loads and produces output in the eval
harness.

---

## Phase 5: Evaluation and analysis

1. **Final test run:** run A, B, C, the base model, and the teacher once each on
   the test set. Produce `results/final_table.md` with CIs and paired
   significance tests (B vs base, B vs teacher, B vs C, A vs B).
2. **Error analysis:** group failures into `wrong_metric`, `wrong_function`
   (e.g. missing `rate`, `avg` instead of `histogram_quantile`),
   `wrong_grouping`, `wrong_window/offset`, `syntax`, and `other`. Categories
   are assigned by heuristics plus a manual pass. Give **5 concrete examples per
   category** (question, gold, prediction, outcome) in
   `results/error_analysis.md`.
3. **Ablations:**
   - Filtered vs unfiltered at 5k (B vs C)
   - 1k vs 5k (A vs B)
   - Accuracy by difficulty tag for every model
4. **Cost and latency:** measured on the eval hardware for the small models and
   from logged API timings for the teacher, written to `results/cost_latency.md`.

**Acceptance:** every number in the tables traces back to a file in
`results/`, regenerated by `make results`.

---

## Phase 6: Packaging

```
data/        schemas/, test/, dev/, train/ (generated, with funnel stats)
verifier/    datagen, Prometheus harness, promtool cross-check, comparator, tests
generate/    taxonomy, teacher prompts, filtering, dedup
train/       configs, training script, run logs
eval/        prompt, output parser, runner, stats (Wilson, bootstrap, McNemar)
results/     generated tables, JSON, error analysis, compute log
README.md    results table first, then method, limitations, how to reproduce
Makefile     data / verify / baseline / train / eval / results targets
```

- **README order:** results table → one-paragraph summary → method →
  **limitations** (synthetic schemas, single-dataset verification can produce
  false positives, n=200 CI width, teacher-bias ceiling) → reproduction steps
  with expected runtime and cost.
- **Hugging Face:** publish the adapter with a model card covering intended
  use, training data description, eval results with CIs, limitations, base
  model license, and prompt format.
- **License:** check base model and teacher terms-of-service on use of
  generated outputs for training before publishing.

**Acceptance:** a fresh clone, following only the README, regenerates the
results tables from the published adapter. Retraining is optional because of
GPU access.

---

## Stretch goals (only after everything above works)

- **Retry loop:** if the query fails to parse or execute, feed the error back to
  the small model once. Report accuracy and latency with and without retry, as
  a separate row; the main comparison stays single-shot.
- **Out-of-distribution check:** about 20–30 real PromQL examples from public
  docs (Prometheus docs, kube-prometheus and node-exporter mixins), each with a
  matching hand-written schema and synthetic data. Report these separately; the
  sample is too small for strong claims.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Verifier false positives (different queries that agree on this data) | Varied data, K timestamps, counter resets, uneven traffic. Measure the rate on a small hand-checked sample and report it. |
| Teacher errors pass the filters | Self-consistency check, manual spot-check, unfiltered ablation. |
| Structure split leaves test patterns uncovered by training | Fine-grained skeletons. Report per-tag coverage of training data. |
| GPU budget overrun | 1.5B model first. Run 3B only if budget remains. Track spend per run. |
| Test leakage through iteration | Sealed test file with checksum, test-run log, dev-only tuning. |
