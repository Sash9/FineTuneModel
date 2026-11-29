"""Error analysis: group every wrong test answer into a category (Phase 5.2).

    python -m eval.errors

Heuristics compare the parsed gold and predicted queries and assign the first
category that applies:
  syntax               the prediction does not parse
  wrong_metric         different set of metric names
  wrong_function       different functions or aggregation operators (e.g. missing rate, max vs topk)
  wrong_grouping       different by/without labels, or on/ignoring/group_left matching
  wrong_window/offset  different range windows, subquery ranges/steps, or offsets
  other                anything else (label matchers, constants, comparison or arithmetic operators)

A manual pass over the main run's failures lives in results/error_overrides.yaml
({id: {category, note}}); overrides win over the heuristic and are marked in the report.

Writes results/error_analysis.md and results/error_analysis.json.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import yaml

from eval.data import load_split
from eval.predictions import PRED_DIR
from verifier.skeleton import Parser, _duration

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OVERRIDES = RESULTS / "error_overrides.yaml"
CATEGORIES = ("syntax", "wrong_metric", "wrong_function", "wrong_grouping", "wrong_window/offset", "other")
# (label, run) in report order; MAIN gets the manual pass and the examples.
RUNS = [("Base small", "base_test_kaggle"), ("Fine-tuned A", "ftA_test"), ("Fine-tuned B", "ftB_test"),
        ("Fine-tuned C", "ftC_test"), ("Teacher", "teacher_test")]
MAIN = "ftB_test"
EXAMPLES = 5


def features(ast: dict) -> dict:
    """Multisets of the parts of a query each category looks at."""
    f = {"metrics": Counter(), "functions": Counter(), "grouping": Counter(), "windows": Counter()}

    def walk(n: dict) -> None:
        t = n["type"]
        if t in ("vectorSelector", "matrixSelector"):
            if n.get("name"):
                f["metrics"][n["name"]] += 1
            if t == "matrixSelector":
                f["windows"][f"range {_duration(n['range'])}"] += 1
        if n.get("offset"):
            f["windows"][f"offset {_duration(n['offset'])}"] += 1
        if t == "subquery":
            f["windows"][f"subquery {_duration(n['range'])}:{_duration(n['step']) if n.get('step') else ''}"] += 1
        if t == "call":
            f["functions"][n["func"]["name"]] += 1
        if t == "aggregation":
            f["functions"][n["op"]] += 1
            if n["grouping"] or n["without"]:
                kind = "without" if n["without"] else "by"
                f["grouping"][f"{n['op']} {kind} ({', '.join(sorted(n['grouping']))})"] += 1
        if t == "binaryExpr" and n.get("matching"):
            m = n["matching"]
            if m.get("on") or m.get("labels") or m.get("card") not in (None, "one-to-one"):
                f["grouping"][f"{'on' if m.get('on') else 'ignoring'} ({', '.join(sorted(m.get('labels') or []))})"
                              f" {m.get('card')} ({', '.join(sorted(m.get('include') or []))})"] += 1
        for key in ("expr", "lhs", "rhs", "param"):
            if isinstance(n.get(key), dict):
                walk(n[key])
        for arg in n.get("args") or []:
            walk(arg)

    walk(ast)
    return f


def categorize(gold: str, candidate: str, outcome: str, parser: Parser) -> tuple[str, list[str]]:
    """(primary category, every category whose heuristic fires)."""
    if outcome == "parse_error" or not candidate.strip():
        return "syntax", ["syntax"]
    fg, fc = features(parser.parse(gold)), features(parser.parse(candidate))
    keys = {"wrong_metric": "metrics", "wrong_function": "functions", "wrong_grouping": "grouping",
            "wrong_window/offset": "windows"}
    fired = [c for c, k in keys.items() if fg[k] != fc[k]]
    return (fired[0] if fired else "other"), (fired or ["other"])


def analyze(parser: Parser, overrides: dict) -> dict:
    questions = {r["id"]: r for r in load_split("test", "phase 5 error analysis: questions for failure examples")}
    out = {}
    for label, run in RUNS:
        rows = [json.loads(l) for l in (PRED_DIR / f"{run}.scored.jsonl").read_text().splitlines() if l.strip()]
        failures = []
        for r in rows:
            if r["outcome"] == "correct":
                continue
            primary, fired = categorize(r["gold"], r["candidate"], r["outcome"], parser)
            o = overrides.get(r["id"]) if run == MAIN else None
            failures.append({
                "id": r["id"], "question": questions[r["id"]]["question"], "schema": r["schema"],
                "axis": r.get("axis"), "tags": r["tags"], "gold": r["gold"], "candidate": r["candidate"],
                "outcome": r["outcome"], "heuristic": primary, "fired": fired,
                "category": o["category"] if o else primary, "manual": bool(o and o["category"] != primary),
                "note": o.get("note", "") if o else "",
            })
        out[run] = {"label": label, "n": len(rows), "failures": failures}
    return out


def topk_vs_max(data: dict) -> dict:
    """Phase 3 flagged 'highest -> topk(1, ...)' examples written with max(): does the model copy that?"""
    train = [json.loads(l) for l in (ROOT / "data" / "train" / "filtered.jsonl").read_text().splitlines() if l.strip()]
    gold_topk1 = lambda q: "topk(1," in q.replace(" ", "")  # noqa: E731
    hits = {}
    for run, d in data.items():
        hits[run] = [f["id"] for f in d["failures"]
                     if gold_topk1(f["gold"]) and "max" in f["candidate"] and "topk" not in f["candidate"]]
    outer_max = re.compile(r"^max\s*(\(|by\b|without\b)")
    return {"train_nested_agg_max": sum(1 for r in train if r["pattern"] == "nested_agg"
                                        and outer_max.match(r["query"])),
            "test_gold_topk1": sum(1 for f in data[MAIN]["failures"] if gold_topk1(f["gold"])),
            "hits": hits}


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def render(data: dict, tk: dict) -> str:
    main = data[MAIN]
    lines = ["# Error analysis (test set)", "",
             "Generated by `python -m eval.errors`; do not edit by hand. Manual categories come from "
             "`results/error_overrides.yaml`.", "",
             "Each wrong answer gets the first category whose heuristic fires (order below), comparing parsed "
             "gold and predicted queries. "
             f"The main run ({main['label']}) also had a manual pass; those categories are marked *(manual)*.", "",
             "## Failures by category", "",
             "Heuristic categories for every run (comparable across runs), plus the main run after the manual pass.",
             "",
             "| Category | " + " | ".join(d["label"] for d in data.values()) + f" | {main['label']} (manual) |",
             "|---|" + "---|" * (len(data) + 1)]
    for c in CATEGORIES:
        lines.append(f"| {c} | " + " | ".join(str(sum(f["heuristic"] == c for f in d["failures"]))
                                             for d in data.values())
                     + f" | {sum(f['category'] == c for f in main['failures'])} |")
    lines.append("| **total wrong** | " + " | ".join(f"**{len(d['failures'])}** / {d['n']}"
                                                  for d in data.values()) + f" | **{len(main['failures'])}** |")
    manual = sum(f["manual"] for f in main["failures"])
    lines += ["", f"Manual pass on {main['label']}: {manual} of {len(main['failures'])} heuristic categories changed.",
              "", f"## {main['label']}: failures by category (manual) and axis", "",
              "| Category | in-schema | unseen-schema |", "|---|---|---|"]
    for c in CATEGORIES:
        fs = [f for f in main["failures"] if f["category"] == c]
        lines.append(f"| {c} | {sum(f['axis'] == 'in_schema' for f in fs)} | "
                     f"{sum(f['axis'] == 'unseen_schema' for f in fs)} |")

    lines += ["", f"## Examples ({main['label']}, up to {EXAMPLES} per category)", ""]
    for c in CATEGORIES:
        fs = sorted([f for f in main["failures"] if f["category"] == c], key=lambda f: f["id"])
        lines += [f"### {c} ({len(fs)})", ""]
        if not fs:
            lines += ["None.", ""]
            continue
        lines += ["| ID | Question | Gold | Prediction | Outcome | Why |", "|---|---|---|---|---|---|"]
        for f in fs[:EXAMPLES]:
            why = f["note"] or ", ".join(x for x in f["fired"] if x != c) or ""
            mark = " *(manual)*" if f["manual"] else ""
            lines.append(f"| {f['id']} | {_cell(f['question'])} | `{_cell(f['gold'])}` | "
                         f"`{_cell(f['candidate']) or '(empty)'}` | {f['outcome']}{mark} | {_cell(why)} |")
        lines.append("")

    lines += ["## Check: `max()` where the convention asks for `topk(1, ...)`", "",
              f"The filtered training set has {tk['train_nested_agg_max']} `nested_agg` examples whose outer operator "
              "is `max` (Phase 3's spot-check estimated about 80), where the \"highest -> topk(1, ...)\" convention "
              "would keep the labels. Wrong test answers whose gold uses `topk(1, ...)` but whose prediction uses "
              "`max` and no `topk`:", "",
              "| Run | Count | IDs |", "|---|---|---|"]
    for run, ids in tk["hits"].items():
        lines.append(f"| {data[run]['label']} | {len(ids)} | {', '.join(ids) or '-'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    overrides = yaml.safe_load(OVERRIDES.read_text()) if OVERRIDES.exists() else {}
    overrides = overrides or {}
    bad = {k: v["category"] for k, v in overrides.items() if v["category"] not in CATEGORIES}
    if bad:
        raise ValueError(f"unknown categories in {OVERRIDES.name}: {bad}")
    with Parser() as parser:
        data = analyze(parser, overrides)
    tk = topk_vs_max(data)
    (RESULTS / "error_analysis.json").write_text(json.dumps({"runs": data, "topk_vs_max": tk}, indent=1,
                                                            sort_keys=True) + "\n")
    text = render(data, tk)
    (RESULTS / "error_analysis.md").write_text(text)
    print(text.split("## Examples")[0])


if __name__ == "__main__":
    main()
