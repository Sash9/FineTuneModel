"""Filter and decontaminate raw teacher examples (Phase 3.2 and 3.3).

    python -m generate.filter

Reads every data/train/raw/*.jsonl and writes:
- data/train/filtered.jsonl    all steps passed (training pools A and B)
- data/train/unfiltered.jsonl  parse + decontamination + dedupe only (ablation C)
- results/data_funnel.md       counts after each step, overall and per pattern

Steps, in order (each example stops at the first it fails):
 1 parse          Prometheus parses the query
 2 execute        no error at any of the K evaluation times
 3 nontrivial     non-empty at some time, not all 0/NaN, no topk/bottomk tie
 4 schema         only metrics and labels from its own schema
 5 exact          normalized query or question differs from every test item
 6 skeleton       skeleton hash differs from every test skeleton
 7 near_dup       question is no closer to a test question than any dev question is
 8 dedupe         not a repeat of an earlier training example (normalized query + question)
For the unfiltered pool, steps 2-4 are skipped.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from eval.data import load_split
from generate.taxonomy import load_taxonomy
from verifier.compare import Verifier
from verifier.items import Item, check_item
from verifier.prom import PromPool, PromQLError
from verifier.schema import load_all
from verifier.skeleton import Parser

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "train"
RAW_DIR = TRAIN_DIR / "raw"
FUNNEL_PATH = ROOT / "results" / "data_funnel.md"
STEPS = ("generated", "parse", "execute", "nontrivial", "schema", "exact", "skeleton", "near_dup", "dedupe")
SHINGLE = 3  # word n-gram size for question similarity


def normalize_question(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9_.:/\-]+", q.lower()))


def shingles(q: str) -> frozenset:
    words = normalize_question(q).split()
    if len(words) < SHINGLE:
        return frozenset([" ".join(words)])
    return frozenset(" ".join(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def max_similarity(q: str, others: list[frozenset]) -> float:
    s = shingles(q)
    return max((jaccard(s, o) for o in others), default=0.0)


def near_dup_threshold(dev: list[dict], test_shingles: list[frozenset]) -> float:
    """Largest similarity any (hand-written, non-duplicate) dev question has to a test question."""
    return max(max_similarity(r["question"], test_shingles) for r in dev)


def load_raw(raw_dir: Path = RAW_DIR) -> list[dict]:
    _, patterns = load_taxonomy()
    tags = {p.id: p.tags for p in patterns}
    out = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            for i, ex in enumerate(rec["examples"]):
                out.append({
                    "id": f"{rec['custom_id']}-{i}", "source": path.stem, "schema": rec["schema"],
                    "pattern": rec["pattern"], "tags": list(tags[rec["pattern"]]),
                    "style": rec["styles"][i] if i < len(rec["styles"]) else None,
                    "question": " ".join(str(ex.get("question", "")).split()),
                    "query": " ".join(str(ex.get("query", "")).split()),
                })
    return out


def run_filters(examples: list[dict], pool: PromPool, parser: Parser, test: list[dict], dev: list[dict]):
    schemas = load_all()
    verifier = Verifier(pool)
    test_norm_q = {parser.normalize(r["gold"]) for r in test}
    test_norm_text = {normalize_question(r["question"]) for r in test}
    test_sk = {r["skeleton_hash"] for r in test}
    test_shingles = [shingles(r["question"]) for r in test]
    threshold = near_dup_threshold(dev, test_shingles)

    funnel = {"filtered": Counter(), "unfiltered": Counter()}
    per_pattern = {"filtered": defaultdict(Counter), "unfiltered": defaultdict(Counter)}
    kept = {"filtered": [], "unfiltered": []}
    seen = {"filtered": set(), "unfiltered": set()}
    drops: dict[str, list] = defaultdict(list)

    for ex in examples:
        reached = ["generated"]
        failed = None
        ok_exec = True
        try:
            if not ex["query"] or not ex["question"]:
                raise PromQLError("parse", "empty", "empty question or query")
            ast = parser.parse(ex["query"])
            reached.append("parse")
        except PromQLError as e:
            failed = ("parse", e.message)
        if failed is None:
            item = Item(ex["id"], ex["schema"], ex["question"], ex["query"], tuple(ex["tags"]))
            rep = check_item(item, verifier, parser, schemas)
            exec_err = [e for e in rep.errors if "error" in e and "unknown" not in e]
            schema_err = [e for e in rep.errors if "unknown" in e]
            trivial = [e for e in rep.errors if e not in exec_err and e not in schema_err]
            for step, errs in (("execute", exec_err), ("nontrivial", trivial), ("schema", schema_err)):
                if errs and ok_exec:
                    ok_exec = False
                    drops[step].append((ex, "; ".join(errs)[:120]))
                elif ok_exec:
                    reached.append(step)
            ex = {**ex, "skeleton_hash": parser.skeleton_hash(ex["query"]), "normalized": parser.normalize(ex["query"])}
            del ast

        # Decontamination applies to both pools; the unfiltered pool skips steps 2-4.
        for pool_name in ("filtered", "unfiltered"):
            steps = list(reached) if pool_name == "filtered" else [s for s in reached if s in ("generated", "parse")]
            if pool_name == "unfiltered" and "parse" in reached:
                steps += ["execute", "nontrivial", "schema"]  # skipped, counted as passed
            alive = failed is None and (pool_name == "unfiltered" or ok_exec)
            for step, cond, why in (
                ("exact", lambda: ex["normalized"] in test_norm_q or normalize_question(ex["question"]) in test_norm_text,
                 "matches a test item"),
                ("skeleton", lambda: ex["skeleton_hash"] in test_sk, "test skeleton"),
                ("near_dup", lambda: max_similarity(ex["question"], test_shingles) > threshold, "near a test question"),
                ("dedupe", lambda: (ex["normalized"], normalize_question(ex["question"])) in seen[pool_name],
                 "repeat"),
            ):
                if not alive:
                    break
                if cond():
                    alive = False
                    if pool_name == "filtered":
                        drops[step].append((ex, why))
                else:
                    steps.append(step)
            for step in steps:
                funnel[pool_name][step] += 1
                per_pattern[pool_name][ex["pattern"]][step] += 1
            if alive:
                seen[pool_name].add((ex["normalized"], normalize_question(ex["question"])))
                kept[pool_name].append({k: ex[k] for k in ("id", "source", "schema", "pattern", "tags", "style",
                                                            "question", "query", "skeleton_hash")})
        if failed:
            drops["parse"].append((ex, failed[1][:120]))
    return kept, funnel, per_pattern, drops, threshold


def render_funnel(funnel, per_pattern, threshold: float, n_raw_requests: int) -> str:
    f, u = funnel["filtered"], funnel["unfiltered"]
    lines = [
        "# Training data funnel",
        "",
        "Generated by `python -m generate.filter`; do not edit by hand (except the spot-check section).",
        "",
        f"Raw requests: {n_raw_requests}. Near-duplicate threshold (max dev-to-test question similarity, "
        f"word {SHINGLE}-gram Jaccard): {threshold:.3f}.",
        "",
        "| Step | Filtered pool | Unfiltered pool (ablation C) |",
        "|---|---|---|",
    ]
    for s in STEPS:
        skipped = " (skipped)" if s in ("execute", "nontrivial", "schema") else ""
        lines.append(f"| {s} | {f[s]} | {u[s]}{skipped} |")
    lines += ["", "## Per pattern (filtered pool)", "",
              "| Pattern | " + " | ".join(STEPS) + " | kept % |", "|---|" + "---|" * (len(STEPS) + 1)]
    for pat in sorted(per_pattern["filtered"]):
        c = per_pattern["filtered"][pat]
        pct = 100 * c["dedupe"] / c["generated"] if c["generated"] else math.nan
        lines.append(f"| {pat} | " + " | ".join(str(c[s]) for s in STEPS) + f" | {pct:.0f}% |")
    tags = Counter()
    for pat, c in per_pattern["filtered"].items():
        for t in next(p.tags for p in load_taxonomy()[1] if p.id == pat):
            tags[t] += c["dedupe"]
    lines += ["", "## Kept examples per tag (filtered pool)", "", "| Tag | Kept |", "|---|---|"]
    lines += [f"| {t} | {n} |" for t, n in sorted(tags.items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    examples = load_raw()
    n_requests = sum(1 for p in RAW_DIR.glob("*.jsonl") for _ in p.read_text().splitlines())
    test = load_split("test", "phase 3 decontamination: compare training data with test items")
    dev = load_split("dev")
    with PromPool() as pool, Parser() as parser:
        kept, funnel, per_pattern, drops, threshold = run_filters(examples, pool, parser, test, dev)
    for name in ("filtered", "unfiltered"):
        (TRAIN_DIR / f"{name}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in kept[name]))
    spot = FUNNEL_PATH.read_text().split("## Spot-check", 1)[1] if FUNNEL_PATH.exists() and \
        "## Spot-check" in FUNNEL_PATH.read_text() else None
    text = render_funnel(funnel, per_pattern, threshold, n_requests)
    if spot:
        text += "\n## Spot-check" + spot
    FUNNEL_PATH.write_text(text)
    (TRAIN_DIR / "drops_sample.json").write_text(json.dumps(
        {k: [{"pattern": e["pattern"], "query": e["query"], "why": w} for e, w in v[:15]] for k, v in drops.items()},
        indent=1) + "\n")
    print(text.split("## Per pattern")[0])
    print(f"kept: {len(kept['filtered'])} filtered, {len(kept['unfiltered'])} unfiltered")


if __name__ == "__main__":
    main()
