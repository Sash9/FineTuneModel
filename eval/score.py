"""Score a prediction file with the verifier.

    python -m eval.score teacher_dev
    python -m eval.score teacher_test --purpose "phase 2 baseline: score teacher"

Re-parses every raw output with the frozen parser (so all models are parsed
identically), checks it against the gold query, and writes
results/predictions/<run>.scored.jsonl with the verdict for each question.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import requests

from eval.data import load_split
from eval.predictions import PRED_DIR, read_run
from eval.prompt import parse_output, prompt_hash
from eval.stats import wilson
from verifier.compare import OUTCOMES, Verifier
from verifier.prom import PromPool


def score_records(gold: list[dict], preds: list[dict], verifier: Verifier) -> list[dict]:
    by_id = {p["id"]: p for p in preds}
    missing = [g["id"] for g in gold if g["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} questions have no prediction, e.g. {missing[:3]}")
    out = []
    for g in gold:
        p = by_id[g["id"]]
        candidate = parse_output(p.get("raw") or "")
        row = {"id": g["id"], "schema": g["schema"], "tags": g["tags"], "axis": g.get("axis"),
               "candidate": candidate, "gold": g["gold"]}
        if p.get("error"):
            row.update(outcome="exec_error", detail=f"generation failed: {p['error']}")
        elif not candidate:
            row.update(outcome="parse_error", detail="empty output")
        else:
            try:
                v = verifier.check(g["schema"], g["gold"], candidate,
                                   ordered=bool(g.get("ordered")), range_query=bool(g.get("range")))
                row.update(outcome=v.outcome, detail=v.detail, per_time=v.per_time, type_mismatch=v.type_mismatch)
            except requests.RequestException as e:  # e.g. a candidate that hits the HTTP timeout
                row.update(outcome="exec_error", detail=f"query failed: {type(e).__name__}")
        out.append(row)
    return out


def summarize(rows: list[dict]) -> str:
    n = len(rows)
    correct = sum(r["outcome"] == "correct" for r in rows)
    valid = sum(r["outcome"] != "parse_error" for r in rows)
    outcomes = Counter(r["outcome"] for r in rows)
    lines = [f"accuracy      {wilson(correct, n).fmt()}  ({correct}/{n})",
             f"syntax-valid  {wilson(valid, n).fmt()}  ({valid}/{n})",
             "outcomes      " + ", ".join(f"{o}={outcomes[o]}" for o in OUTCOMES)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="prediction run name in results/predictions/")
    ap.add_argument("--purpose", help="required when the run is on the test split")
    ap.add_argument("--partial", action="store_true", help="score only questions that have a prediction (smoke tests)")
    a = ap.parse_args()

    preds, meta = read_run(a.run)
    if meta.get("prompt_hash") != prompt_hash():
        print(f"warning: run used prompt {meta.get('prompt_hash')}, current prompt is {prompt_hash()}")
    gold = load_split(meta["split"], a.purpose)
    if a.partial:
        have = {p["id"] for p in preds}
        gold = [g for g in gold if g["id"] in have]
    with PromPool() as pool:
        rows = score_records(gold, preds, Verifier(pool))
    path = PRED_DIR / f"{a.run}.scored.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"{a.run} ({meta['model']}, {meta['split']})\n{summarize(rows)}\nwrote {path}")


if __name__ == "__main__":
    main()
