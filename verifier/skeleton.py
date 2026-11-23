"""Structural skeletons of PromQL queries, for the test/dev split and decontamination.

A query is parsed by Prometheus itself (`/api/v1/parse_query`) and re-rendered
canonically. In a skeleton:

    metric names -> M      label names -> L (except le, quantile, __name__)
    label values -> V      durations   -> D      numbers -> N

Functions, operators, aggregations, by/without, on/ignoring/group_left/right,
bool, offset and @ modifiers, and the number and kind of label matchers are
kept. So `histogram_quantile(0.95, sum by (le, route) (rate(x_bucket[5m])))`
becomes `histogram_quantile(N, sum by (L, le) (rate(M[D])))`, which differs
from the `by (le)` form.

`normalize()` renders the same canonical form with concrete values, for exact
duplicate detection (matcher order, parentheses and whitespace don't matter).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from verifier.prom import TSDB_ROOT, PromQLError, PromServer

# Label names whose role is fixed by PromQL semantics, so they stay literal.
SPECIAL_LABELS = {"le", "quantile", "__name__"}


class Parser:
    """Parses PromQL with a Prometheus server on an empty TSDB."""

    def __init__(self, tsdb: Path = TSDB_ROOT / "_parser"):
        tsdb.mkdir(parents=True, exist_ok=True)
        self._server = PromServer("_parser", tsdb)
        self._cache: dict[str, dict] = {}

    def parse(self, expr: str) -> dict:
        if expr not in self._cache:
            resp = self._server.session.post(f"{self._server.url}/api/v1/parse_query", data={"query": expr}, timeout=15)
            body = resp.json()
            if body.get("status") != "success":
                raise PromQLError("parse", body.get("errorType", "unknown"), body.get("error", ""))
            self._cache[expr] = body["data"]
        return self._cache[expr]

    def skeleton(self, expr: str) -> str:
        return render(self.parse(expr), abstract=True)

    def skeleton_hash(self, expr: str) -> str:
        return hashlib.sha256(self.skeleton(expr).encode()).hexdigest()[:16]

    def normalize(self, expr: str) -> str:
        return render(self.parse(expr), abstract=False)

    def __enter__(self) -> "Parser":
        self._server.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.stop()


def _duration(ms: int) -> str:
    if ms == 0:
        return "0s"
    sign, ms = ("-", -ms) if ms < 0 else ("", ms)
    out = []
    for unit, size in (("d", 86_400_000), ("h", 3_600_000), ("m", 60_000), ("s", 1000), ("ms", 1)):
        if ms >= size:
            out.append(f"{ms // size}{unit}")
            ms %= size
    return sign + "".join(out)


def render(node: dict, abstract: bool) -> str:
    """Canonical text for an AST node. abstract=True gives the skeleton."""
    r = lambda n: render(n, abstract)  # noqa: E731
    dur = (lambda ms: "D") if abstract else _duration
    label = (lambda name: name if name in SPECIAL_LABELS else "L") if abstract else (lambda name: name)
    t = node["type"]

    if t == "numberLiteral":
        return "N" if abstract else node["val"]
    if t == "stringLiteral":
        return "V" if abstract else json.dumps(node["val"])
    if t == "parenExpr":
        return r(node["expr"])
    if t == "unaryExpr":
        return f"{node['op']}({r(node['expr'])})"
    if t in ("vectorSelector", "matrixSelector"):
        return _selector(node, abstract, dur, label)
    if t == "subquery":
        step = dur(node["step"]) if node.get("step") else ""
        return f"({r(node['expr'])})[{dur(node['range'])}:{step}]" + _modifiers(node, abstract, dur)
    if t == "call":
        return f"{node['func']['name']}({', '.join(r(a) for a in node['args'])})"
    if t == "aggregation":
        args = ([r(node["param"])] if node.get("param") else []) + [r(node["expr"])]
        clause = ""
        if node["grouping"] or node["without"]:
            names = sorted(label(g) for g in node["grouping"])
            clause = f" {'without' if node['without'] else 'by'} ({', '.join(names)})"
        return f"{node['op']}{clause} ({', '.join(args)})"
    if t == "binaryExpr":
        return _binary(node, abstract, label)
    raise ValueError(f"unknown AST node type {t!r}")


def _selector(node: dict, abstract: bool, dur, label) -> str:
    name = node.get("name") or ""
    matchers = []
    for m in node["matchers"]:
        if name and m["name"] == "__name__":
            continue  # already expressed by the metric name
        value = "V" if abstract else json.dumps(m["value"])
        matchers.append(f"{label(m['name'])}{m['type']}{value}")
    text = ("M" if abstract and name else name) + ("{" + ", ".join(sorted(matchers)) + "}" if matchers else "")
    if node["type"] == "matrixSelector":
        text += f"[{dur(node['range'])}]"
    return text + _modifiers(node, abstract, dur)


def _modifiers(node: dict, abstract: bool, dur) -> str:
    out = ""
    if node.get("offset"):
        out += f" offset {dur(node['offset'])}"
    if node.get("timestamp") is not None:
        out += " @ " + ("N" if abstract else f"{node['timestamp'] / 1000:g}")
    elif node.get("startOrEnd"):
        out += f" @ {node['startOrEnd']}()"
    for flag in ("anchored", "smoothed"):
        if node.get(flag):
            out += f" {flag}"
    return out


def _binary(node: dict, abstract: bool, label) -> str:
    def side(n: dict) -> str:
        while n["type"] == "parenExpr":  # unwrap first, so grouping is decided by the tree alone
            n = n["expr"]
        text = render(n, abstract)
        return f"({text})" if n["type"] == "binaryExpr" else text

    op = node["op"] + (" bool" if node.get("bool") else "")
    m = node.get("matching")
    if m:
        names = ", ".join(sorted(label(x) for x in m.get("labels") or []))
        if m.get("on"):
            op += f" on ({names})"
        elif names:
            op += f" ignoring ({names})"
        include = ", ".join(sorted(label(x) for x in m.get("include") or []))
        if m.get("card") == "many-to-one":
            op += f" group_left ({include})"
        elif m.get("card") == "one-to-many":
            op += f" group_right ({include})"
    return f"{side(node['lhs'])} {op} {side(node['rhs'])}"


def used_names(node: dict) -> tuple[set[str], set[str], set[str]]:
    """(metric names selected, label names referenced, label names created) in an AST."""
    metrics: set[str] = set()
    labels: set[str] = set()
    created: set[str] = set()

    def walk(n: dict) -> None:
        t = n["type"]
        if t in ("vectorSelector", "matrixSelector"):
            if n.get("name"):
                metrics.add(n["name"])
            labels.update(m["name"] for m in n["matchers"] if m["name"] != "__name__")
        elif t == "aggregation":
            labels.update(n["grouping"])
            if n["op"] == "count_values" and n.get("param"):
                created.add(n["param"]["val"])
        elif t == "binaryExpr" and n.get("matching"):
            labels.update(n["matching"].get("labels") or [])
            labels.update(n["matching"].get("include") or [])
        elif t == "call" and n["func"]["name"] in ("label_replace", "label_join"):
            created.add(n["args"][1]["val"])
        for key in ("expr", "lhs", "rhs", "param"):
            if isinstance(n.get(key), dict):
                walk(n[key])
        for arg in n.get("args") or []:
            walk(arg)

    walk(node)
    return metrics, labels, created
