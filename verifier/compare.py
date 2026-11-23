"""Decide whether a candidate PromQL query is equivalent to a gold query.

Both are evaluated as instant queries at K fixed timestamps (and optionally as
a range query) on the schema's sample data, and the results are compared as
sets keyed on their label sets:

- `__name__` is ignored, since whether it survives depends on which functions run.
- Order is ignored unless the item asks for ordered output (sort/topk questions).
- Values must match within a relative tolerance; NaN only matches NaN.
- A scalar and a one-element vector are treated as equal, and the mismatch is recorded.
- Two empty results match (e.g. `absent()` while the series is still present).

Outcome categories, used in all later analysis:
parse_error, exec_error, empty_result, wrong_labels, wrong_values, correct.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from verifier.datagen import WINDOW_START
from verifier.prom import PromPool, PromQLError, QueryResult

# K=5 instant-evaluation times. All are at least 2h into the window, so a
# `[1h]` range with `offset 1h` always has data; odd minutes avoid lining up
# with event boundaries.
EVAL_OFFSETS = (2 * 3600 + 3 * 60, 2 * 3600 + 51 * 60, 3 * 3600 + 37 * 60, 4 * 3600 + 22 * 60, 5 * 3600 + 48 * 60)
EVAL_TIMES = tuple(WINDOW_START + o for o in EVAL_OFFSETS)
# Range queries for trend questions cover the same span at a 5m step.
RANGE_START, RANGE_END, RANGE_STEP = WINDOW_START + 2 * 3600, WINDOW_START + 6 * 3600, 300

DEFAULT_RTOL = 1e-6
# Looser tolerance for quantile estimates, which interpolate and are sensitive
# to float summation order.
QUANTILE_RTOL = 1e-3
ABS_TOL = 1e-9

OUTCOMES = ("parse_error", "exec_error", "empty_result", "wrong_labels", "wrong_values", "correct")

Key = frozenset  # frozenset of (label, value) pairs


@dataclass
class Verdict:
    outcome: str
    detail: str = ""
    per_time: list[str] = field(default_factory=list)  # outcome at each evaluation
    type_mismatch: bool = False  # scalar vs one-element vector

    @property
    def correct(self) -> bool:
        return self.outcome == "correct"


def _float(text: str) -> float:
    return float(text)  # Prometheus emits "NaN", "+Inf", "-Inf", which float() accepts


def values_match(a: float, b: float, rtol: float = DEFAULT_RTOL) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=rtol, abs_tol=ABS_TOL)


def _key(metric: dict, keep_name: bool) -> Key:
    return frozenset((k, v) for k, v in metric.items() if keep_name or k != "__name__")


def _keyed(series: list[dict], field_name: str, keep_name: bool) -> list[tuple[Key, object]]:
    return [(_key(s["metric"], keep_name), s[field_name]) for s in series]


def _normalize(gold: QueryResult, cand: QueryResult):
    """Return (gold_items, cand_items, type_mismatch) as ordered (key, value) lists."""
    gtype, ctype = gold.result_type, cand.result_type
    if gtype == "matrix" or ctype == "matrix":
        if gtype != ctype:
            raise TypeError(f"cannot compare {gtype} with {ctype}")
        field_name = "values"
    else:
        field_name = "value"

    mismatch = False
    if gtype == "scalar" or ctype == "scalar":
        mismatch = gtype != ctype

        def one(r: QueryResult):
            if r.result_type == "scalar":
                return [(Key(), r.result)]
            # A one-element vector compares to a scalar by value alone.
            return [(Key(), s["value"]) for s in r.result] if len(r.result) == 1 else _keyed(r.result, "value", False)

        return one(gold), one(cand), mismatch

    # Drop __name__ unless that makes two series in one result collide.
    for keep_name in (False, True):
        g = _keyed(gold.result, field_name, keep_name)
        c = _keyed(cand.result, field_name, keep_name)
        if len({k for k, _ in g}) == len(g) and len({k for k, _ in c}) == len(c):
            return g, c, mismatch
    raise ValueError("result has duplicate label sets")


def _fmt_key(key: Key) -> str:
    return "{" + ", ".join(f'{k}="{v}"' for k, v in sorted(key)) + "}"


def _point_values(value) -> list[tuple[float, float]]:
    """Instant value [ts, "v"] or range values [[ts, "v"], ...] -> [(ts, v), ...]."""
    if value and isinstance(value[0], list):
        return [(float(t), _float(v)) for t, v in value]
    return [(float(value[0]), _float(value[1]))]


def compare_results(gold: QueryResult, cand: QueryResult, ordered: bool = False,
                    rtol: float = DEFAULT_RTOL) -> Verdict:
    """Compare two successful query results at one evaluation."""
    try:
        g, c, mismatch = _normalize(gold, cand)
    except (TypeError, ValueError) as e:
        return Verdict("wrong_labels", str(e))

    if not g and not c:
        return Verdict("correct", type_mismatch=mismatch)
    if g and not c:
        return Verdict("empty_result", f"gold has {len(g)} series, candidate none", type_mismatch=mismatch)

    gmap, cmap = dict(g), dict(c)
    if gmap.keys() != cmap.keys():
        missing = sorted(_fmt_key(k) for k in gmap.keys() - cmap.keys())[:3]
        extra = sorted(_fmt_key(k) for k in cmap.keys() - gmap.keys())[:3]
        return Verdict("wrong_labels", f"missing {missing}, extra {extra}", type_mismatch=mismatch)

    for key, gval in gmap.items():
        gpts, cpts = _point_values(gval), _point_values(cmap[key])
        if [t for t, _ in gpts] != [t for t, _ in cpts]:
            return Verdict("wrong_values", f"{_fmt_key(key)}: different timestamps", type_mismatch=mismatch)
        for (t, gv), (_, cv) in zip(gpts, cpts):
            if not values_match(gv, cv, rtol):
                return Verdict("wrong_values", f"{_fmt_key(key)} @{t:.0f}: gold {gv}, candidate {cv}",
                               type_mismatch=mismatch)

    if ordered and not _same_order(g, c, rtol):
        return Verdict("wrong_values", "series in a different order", type_mismatch=mismatch)
    return Verdict("correct", type_mismatch=mismatch)


def _same_order(g: list, c: list, rtol: float) -> bool:
    """Candidate order matches gold, allowing any order among tied gold values."""
    gvals = [_point_values(v)[0][1] for _, v in g]
    groups, start = [], 0
    for i in range(1, len(g) + 1):
        if i == len(g) or not values_match(gvals[i], gvals[start], rtol):
            groups.append({k for k, _ in g[start:i]})
            start = i
    pos = 0
    for group in groups:
        if {k for k, _ in c[pos : pos + len(group)]} != group:
            return False
        pos += len(group)
    return True


def rtol_for(gold: str) -> float:
    return QUANTILE_RTOL if re.search(r"\bhistogram_quantile\s*\(|\bquantile(_over_time)?\s*\(", gold) else DEFAULT_RTOL


class Verifier:
    """Scores candidate queries against gold queries on the sample data."""

    def __init__(self, pool: PromPool, times: tuple[int, ...] = EVAL_TIMES):
        self.pool = pool
        self.times = times
        self._cache: dict[tuple, list] = {}

    def _instant(self, schema: str, expr: str) -> list[QueryResult | PromQLError]:
        key = ("instant", schema, expr)
        if key not in self._cache:
            out = []
            for t in self.times:
                try:
                    out.append(self.pool.query(schema, expr, t))
                except PromQLError as e:
                    out.append(e)
            self._cache[key] = out
        return self._cache[key]

    def _range(self, schema: str, expr: str) -> QueryResult | PromQLError:
        key = ("range", schema, expr)
        if key not in self._cache:
            try:
                self._cache[key] = self.pool.query_range(schema, expr, RANGE_START, RANGE_END, RANGE_STEP)
            except PromQLError as e:
                self._cache[key] = e
        return self._cache[key]

    def gold_results(self, schema: str, gold: str) -> list[QueryResult]:
        """Gold results at every evaluation time; raises if the gold query itself fails."""
        results = self._instant(schema, gold)
        for r in results:
            if isinstance(r, PromQLError):
                raise r
        return results

    def check(self, schema: str, gold: str, candidate: str, ordered: bool = False,
              range_query: bool = False, rtol: float | None = None) -> Verdict:
        rtol = rtol_for(gold) if rtol is None else rtol
        gold_runs = self.gold_results(schema, gold)
        cand_runs = self._instant(schema, candidate)
        if range_query:
            gold_runs = gold_runs + [self._range(schema, gold)]
            cand_runs = cand_runs + [self._range(schema, candidate)]
            if isinstance(gold_runs[-1], PromQLError):
                raise gold_runs[-1]

        per_time, first_failure, mismatch = [], None, False
        for g, c in zip(gold_runs, cand_runs):
            if isinstance(c, PromQLError):
                v = Verdict(f"{c.kind}_error", c.message)
            else:
                v = compare_results(g, c, ordered=ordered, rtol=rtol)
            per_time.append(v.outcome)
            mismatch |= v.type_mismatch
            if not v.correct and first_failure is None:
                first_failure = v
        if first_failure is None:
            return Verdict("correct", per_time=per_time, type_mismatch=mismatch)
        return Verdict(first_failure.outcome, first_failure.detail, per_time, mismatch)
