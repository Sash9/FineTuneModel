"""Hand-written question items: loading, validation and gold-query checks.

Source files are data/questions/<schema>.yaml:

    schema: checkout_api
    items:
      - id: checkout-001
        question: How many open connections does checkout-1 have right now?
        gold: active_connections{instance="checkout-1:8080"}
        tags: [selector]
        ordered: false   # optional: result order matters (sort/topk questions)
        range: false     # optional: also compare as a range query (trend questions)

`python -m verifier.items` runs every gold query and reports problems.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from verifier.compare import Verifier
from verifier.prom import PromPool, PromQLError
from verifier.schema import Schema, load_all
from verifier.skeleton import Parser, render, used_names

QUESTIONS_DIR = Path(__file__).resolve().parents[1] / "data" / "questions"

# Difficulty tags from the plan; each needs at least 12 test items.
CORE_TAGS = (
    "selector", "rate", "agg_by", "histogram_quantile", "ratio",
    "offset", "subquery", "topk", "absent_or", "binary_on",
)
EXTRA_TAGS = ("over_time",)
TAGS = CORE_TAGS + EXTRA_TAGS


@dataclass(frozen=True)
class Item:
    id: str
    schema: str
    question: str
    gold: str
    tags: tuple[str, ...]
    ordered: bool = False
    range: bool = False

    def to_dict(self) -> dict:
        d = {"id": self.id, "schema": self.schema, "question": self.question, "gold": self.gold,
             "tags": list(self.tags)}
        if self.ordered:
            d["ordered"] = True
        if self.range:
            d["range"] = True
        return d


@dataclass
class Report:
    item: Item
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    nonempty: int = 0


def load_pool(questions_dir: Path = QUESTIONS_DIR) -> list[Item]:
    schemas = load_all()
    items, ids, questions = [], set(), set()
    for path in sorted(questions_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        schema = raw["schema"]
        if schema not in schemas or path.stem != schema:
            raise ValueError(f"{path.name}: schema must exist and match the file name")
        for r in raw["items"]:
            item = Item(r["id"], schema, " ".join(r["question"].split()), " ".join(r["gold"].split()),
                        tuple(r["tags"]), bool(r.get("ordered")), bool(r.get("range")))
            if item.id in ids:
                raise ValueError(f"duplicate id {item.id}")
            if item.question.lower() in questions:
                raise ValueError(f"duplicate question in {item.id}")
            bad = set(item.tags) - set(TAGS)
            if not item.tags or bad:
                raise ValueError(f"{item.id}: unknown or missing tags {sorted(bad)}")
            ids.add(item.id)
            questions.add(item.question.lower())
            items.append(item)
    return items


def schema_violations(ast: dict, schema: Schema) -> list[str]:
    """Metric and label names the query uses that the schema doesn't define."""
    metrics, labels, created = used_names(ast)
    out = [f"unknown metric {m}" for m in sorted(metrics - schema.series_names())]
    out += [f"unknown label {l}" for l in sorted(labels - schema.label_names() - created - {"__name__"})]
    return out


def _values(result) -> list[float]:
    if result.result_type == "scalar":
        return [float(result.result[1])]
    return [float(s["value"][1]) for s in result.result]


def check_item(item: Item, verifier: Verifier, parser: Parser, schemas: dict[str, Schema]) -> Report:
    rep = Report(item)
    try:
        ast = parser.parse(item.gold)
    except PromQLError as e:
        rep.errors.append(f"parse error: {e.message}")
        return rep
    rep.errors += schema_violations(ast, schemas[item.schema])
    try:
        results = verifier.gold_results(item.schema, item.gold)
        if item.range:
            verifier.check(item.schema, item.gold, item.gold, range_query=True)
    except PromQLError as e:
        rep.errors.append(f"{e.kind} error: {e.message}")
        return rep

    rep.nonempty = sum(bool(r.result) for r in results if r.result_type != "scalar") + \
        sum(1 for r in results if r.result_type == "scalar")
    values = [v for r in results for v in _values(r)]
    if rep.nonempty == 0:
        rep.errors.append("empty at every evaluation time")
    elif all(v == 0 or math.isnan(v) for v in values):
        rep.errors.append("every value is 0 or NaN")
    if any(math.isnan(v) or math.isinf(v) for v in values):
        rep.warnings.append("contains NaN/Inf")
    if rep.nonempty and len({repr(r.result) if r.result_type == "scalar" else
                             repr(sorted((sorted(s["metric"].items()), s["value"][1]) for s in r.result))
                             for r in results}) == 1:
        rep.warnings.append("identical result at every evaluation time")
    if rep.nonempty < 3 and "absent_or" not in item.tags:
        rep.warnings.append(f"non-empty at only {rep.nonempty}/5 times")
    rep.errors += topk_ties(ast, item.schema, verifier)
    return rep


def _rank_nodes(node: dict) -> list[dict]:
    """Every topk/bottomk aggregation in an AST."""
    out = [node] if node["type"] == "aggregation" and node["op"] in ("topk", "bottomk") else []
    for key in ("expr", "lhs", "rhs", "param"):
        if isinstance(node.get(key), dict):
            out += _rank_nodes(node[key])
    for arg in node.get("args") or []:
        out += _rank_nodes(arg)
    return out


def topk_ties(ast: dict, schema: str, verifier: Verifier) -> list[str]:
    """topk(k, X) is ambiguous when X's k-th and (k+1)-th values tie: engines may pick either."""
    errors = []
    for node in _rank_nodes(ast):
        if node["grouping"] or node["without"] or node["param"]["type"] != "numberLiteral":
            continue  # per-group ranking; not checked
        k = int(float(node["param"]["val"]))
        inner = render(node["expr"], abstract=False)
        for t, r in zip(verifier.times, verifier.gold_results(schema, inner)):
            vals = sorted((float(s["value"][1]) for s in r.result), reverse=node["op"] == "topk")
            if len(vals) > k and vals[k - 1] == vals[k]:
                errors.append(f"{node['op']}({k}) tie at t={t}: {vals[k - 1]}")
    return errors


def check_all(items: list[Item], pool: PromPool, parser: Parser) -> list[Report]:
    verifier, schemas = Verifier(pool), load_all()
    return [check_item(i, verifier, parser, schemas) for i in items]


def main() -> None:
    ap = argparse.ArgumentParser(description="Check every gold query in data/questions/.")
    ap.add_argument("--schema", action="append", help="only these schemas")
    ap.add_argument("--verbose", "-v", action="store_true", help="also print warnings")
    args = ap.parse_args()

    items = [i for i in load_pool() if not args.schema or i.schema in args.schema]
    with PromPool() as pool, Parser() as parser:
        reports = check_all(items, pool, parser)
        skeletons = Counter(parser.skeleton_hash(i.gold) for i in items)

    failed = [r for r in reports if r.errors]
    for r in reports:
        if r.errors or (args.verbose and r.warnings):
            print(f"{r.item.id}: {'; '.join(r.errors + r.warnings)}")
            print(f"    {r.item.gold}")
    tags = Counter(t for i in items for t in i.tags)
    print(f"\n{len(items)} items, {len(failed)} failing, {len(skeletons)} distinct skeletons")
    print("tags: " + ", ".join(f"{t}={tags[t]}" for t in TAGS))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
