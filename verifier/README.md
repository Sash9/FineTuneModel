# Verifier

Decides whether a candidate PromQL query is correct by running it, and the gold
query, on synthetic sample data in a real Prometheus (v3.15.1), then comparing
the results.

| File | Role |
|---|---|
| `schema.py` | Loads and validates `data/schemas/*.yaml`; renders the prompt text. |
| `datagen.py` | Seeded 6h sample data per schema, as OpenMetrics (`make data`). |
| `prom.py` | Backfills each schema into its own TSDB and serves it with Prometheus over HTTP. |
| `compare.py` | Evaluates gold and candidate, compares results, assigns an outcome. |
| `promtool_check.py` | Independent cross-check of gold queries with `promtool test rules`. |

## Backend options investigated

| | Local Prometheus + HTTP API | `promtool test rules` |
|---|---|---|
| How | `promtool tsdb create-blocks-from openmetrics`, start Prometheus on the blocks, call `/api/v1/query` and `/api/v1/query_range` | YAML `input_series` in expanded notation plus `promql_expr_test` with `exp_samples` |
| Returns the actual result | Yes, as JSON | Only on failure, as text (`exp:` vs `got:`) |
| Speed | ~1 s to start a server; then milliseconds per query | One process per test file; it re-parses all input series each time (a few seconds per schema) |
| Range queries | Yes | No. Instant evaluation at `eval_time` only. |
| Parse errors | Structured: `errorType: bad_data` → `parse_error`; `execution` → `exec_error` | Reported as test failure text |
| Value comparison | Ours (`compare.py`), with tolerances | Exact. 1.70781893 ≠ 1.7078189296666666. |
| NaN | Ours: NaN matches NaN | **NaN never equals NaN**, so a correct NaN expectation still fails |
| Real timestamps | Yes | Yes, via `start_timestamp` (without it, `time()` returns offsets from 0) |
| Good for | Main verifier for scoring and filtering | Cross-check of gold queries; CI-friendly |

**Decision:** Prometheus over HTTP is the main verifier. promtool re-checks
every gold query once, using the HTTP results as its expected samples. Since
promtool runs its own in-process engine on data loaded from a different format
(expanded-notation YAML, not TSDB blocks), agreement shows that backfill,
retention, lookback and timestamp alignment did not distort the results.

For results containing NaN, the cross-check verifies `(q) == (q)` (the
non-NaN values) and `(q) != bool (q)` (which series are NaN). Neither result
contains NaN, so promtool's exact comparison still applies. Range queries are
not cross-checked.

## What counts as a correct answer

- Gold and candidate are evaluated as **instant queries at K=5 fixed
  timestamps**: 2h03m, 2h51m, 3h37m, 4h22m and 5h48m into the window. All are at
  least 2h in, so `[1h]` with `offset 1h` always has data. Trend questions also
  run a range query from 2h to 6h at a 5m step.
- Results are compared as **sets keyed on label set**, ignoring `__name__`. If
  dropping `__name__` would make two series in one result collide, it is kept.
- **Order is ignored** unless the item is marked `ordered` (sort and top-k
  questions). Then the candidate's order must match, with tied values allowed
  in any order.
- **Values** must match within a relative tolerance of 1e-6 (absolute 1e-9
  near zero), or 1e-3 when the gold uses `histogram_quantile`, `quantile` or
  `quantile_over_time`. `NaN` only matches `NaN`; infinities must match in sign.
- **Scalar vs one-element vector** compare by value, and `type_mismatch` is
  recorded on the verdict.
- **Two empty results match.** This matters for `absent()` while a series is
  still present.
- The candidate is `correct` only if it matches at **all** evaluations.
  Otherwise its outcome is that of the first evaluation that fails, and
  `per_time` keeps every evaluation's outcome.

### Outcome categories

| Outcome | Meaning |
|---|---|
| `parse_error` | Prometheus rejected the query as invalid (`bad_data`). |
| `exec_error` | Valid syntax, but evaluation failed (e.g. many-to-many matching). |
| `empty_result` | Gold returned series; the candidate returned none. |
| `wrong_labels` | The two series sets differ (wrong grouping, filter or metric). |
| `wrong_values` | Same series, different numbers or wrong order. |
| `correct` | Equal at every evaluation. |

## Known limits

- **False positives.** Two queries that agree on this dataset can still differ
  on other data. Varied data across K timestamps, counter resets, uneven traffic
  and incidents reduce this risk but do not remove it. Example observed while
  testing: `delta(c[1h]) / 3600` equals `rate(c[1h])` on a counter whose window
  has no reset, and was caught only at the 2 of 5 timestamps whose window
  includes a restart.
- **Strict grouping.** A semantically reasonable query that groups by
  different labels (e.g. `by (route, method)` when the question implies
  `by (route)`) counts as wrong, on purpose.
- **Gold-dependent.** The verifier measures agreement with the gold query. It
  cannot detect a gold query that answers the question wrongly; that is what
  the hand-review of the test set is for.
- **Synthetic data.** Six hours of generated data per schema. Long offsets
  (`offset 1w`) and anything needing more than 2h of history before 2h03m
  cannot be evaluated.
