"""Cross-check gold queries with `promtool test rules`, a second evaluation path.

The HTTP verifier queries a Prometheus server over backfilled TSDB blocks.
This module instead feeds the same sample data to promtool as `input_series`,
uses the HTTP results as `exp_samples`, and asks promtool's in-process engine
to evaluate every gold query at the same K timestamps. If promtool passes, the
two paths agree exactly.

promtool quirks this works around:
- NaN never equals NaN in promtool's comparison. For results containing NaN,
  the query is checked as `(q) == (q)` (non-NaN values) plus `(q) != bool (q)`
  (which series are NaN), both of which have no NaN in their results.
- Only instant queries are supported, so range queries are not cross-checked.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import yaml

from verifier.compare import EVAL_TIMES, Verifier
from verifier.datagen import STEP, WINDOW_START, fmt_labels, fmt_value, generate
from verifier.prom import PROM_DIR, QueryResult
from verifier.schema import Schema

PROMTOOL_TIMEOUT = 600


def input_series(schema: Schema, seed: int | None = None) -> list[dict]:
    """The schema's sample data in promtool expanded notation ('_' = no sample)."""
    data = generate(schema) if seed is None else generate(schema, seed)
    out = []
    for series in data.values():
        for s in series:
            values = " ".join("_" if math.isnan(v) else fmt_value(v) for v in s.values)
            out.append({"series": s.name + fmt_labels(s.labels), "values": values})
    return out


def _yaml_value(text: str) -> float:
    return float(text)  # yaml.safe_dump writes inf as .inf; NaN never reaches here


def _exp_samples(result: QueryResult) -> list[dict]:
    if result.result_type == "scalar":
        return [{"value": _yaml_value(result.result[1])}]
    return [{"labels": fmt_labels_with_name(s["metric"]), "value": _yaml_value(s["value"][1])} for s in result.result]


def fmt_labels_with_name(metric: dict) -> str:
    labels = {k: v for k, v in metric.items() if k != "__name__"}
    return metric.get("__name__", "") + (fmt_labels(labels) or "{}")


def _has_nan(result: QueryResult) -> bool:
    if result.result_type == "scalar":
        return math.isnan(float(result.result[1]))
    return any(math.isnan(float(s["value"][1])) for s in result.result)


def _tests_for(verifier: Verifier, schema: str, gold: str) -> list[tuple[str, int, list[dict]]]:
    """(expr, eval_time, exp_samples) entries that check `gold` at every K time."""
    out = []
    for t, result in zip(verifier.times, verifier.gold_results(schema, gold)):
        if not _has_nan(result):
            out.append((gold, t, _exp_samples(result)))
            continue
        nan_check = f"({gold}) != bool ({gold})"
        out.append((nan_check, t, _exp_samples(verifier.pool.query(schema, nan_check, t))))
        if result.result_type != "scalar":
            not_nan = f"({gold}) == ({gold})"
            out.append((not_nan, t, _exp_samples(verifier.pool.query(schema, not_nan, t))))
    return out


def build_test_file(schema: Schema, golds: list[str], verifier: Verifier) -> tuple[str, dict]:
    """Return the promtool test YAML and a map from (quoted expr, time) to gold query."""
    tests, owner = [], {}
    for gold in golds:
        for expr, t, samples in _tests_for(verifier, schema.name, gold):
            tests.append({"expr": expr, "eval_time": f"{t - WINDOW_START}s", "exp_samples": samples})
            owner[(json.dumps(expr), f"{t - WINDOW_START}s")] = gold
    doc = {
        "rule_files": [],
        "evaluation_interval": f"{STEP}s",
        "tests": [{
            "interval": f"{STEP}s",
            "start_timestamp": WINDOW_START,
            "input_series": input_series(schema),
            "promql_expr_test": tests,
        }],
    }
    return yaml.safe_dump(doc, sort_keys=False, width=1 << 30), owner


_FAILURE = re.compile(r'expr: (".*?(?<!\\)"), time: (\S+?),')


def _promtool_time(text: str) -> str:
    """promtool prints durations like '2h3m'; normalize to seconds like our keys."""
    seconds = sum(int(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"(\d+)([hms])", text))
    return f"{seconds}s"


def cross_check(schema: Schema, golds: list[str], verifier: Verifier) -> dict[str, list[str]]:
    """Run promtool on every gold query. Returns {gold: [failure messages]}; empty means agreement."""
    text, owner = build_test_file(schema, golds, verifier)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{schema.name}_test.yaml"
        path.write_text(text)
        proc = subprocess.run(
            [str(PROM_DIR / "promtool"), "test", "rules", str(path)],
            capture_output=True, text=True, timeout=PROMTOOL_TIMEOUT,
        )
    if proc.returncode == 0:
        return {}

    output = proc.stdout + proc.stderr
    failures: dict[str, list[str]] = {}
    matches = list(_FAILURE.finditer(output))
    for m, nxt in zip(matches, matches[1:] + [None]):
        message = output[m.start() : nxt.start() if nxt else len(output)].strip()
        gold = owner.get((m.group(1), _promtool_time(m.group(2))), m.group(1))
        failures.setdefault(gold, []).append(message)
    if not failures:
        # promtool failed for a reason other than a value mismatch (e.g. bad YAML).
        raise RuntimeError(f"promtool failed for {schema.name}:\n{output[-3000:]}")
    return failures
