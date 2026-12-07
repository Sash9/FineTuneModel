"""Build results tables from scored prediction files. No number here is typed by hand.

    python -m eval.report baseline
    python -m eval.report final

Reads results/predictions/<run>.scored.jsonl and .meta.json plus
results/prices.json, and writes results/<name>.json and results/<name>_table.md.

Cost per 1,000 queries:
- API models: input and output tokens x list price.
- Local models: GPU $/hr x generation wall-clock (model load and warm-up
  excluded) / queries, on the hardware named in the run's metadata.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from eval.predictions import PRED_DIR
from eval.stats import latency_summary, mcnemar, paired_bootstrap, wilson
from verifier.compare import OUTCOMES
from verifier.items import CORE_TAGS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRICES = RESULTS / "prices.json"

BASE, TEACHER = "Base small (Qwen2.5-Coder-1.5B-Instruct)", "Teacher (Claude Sonnet 5.5)"
FT_A, FT_B, FT_C = "Fine-tuned A (1k filtered)", "Fine-tuned B (4.5k filtered)", "Fine-tuned C (4.5k unfiltered)"
FT_B3B = "Follow-up B3B (3B base, B's data)"

# name -> models as (label, run prefix[, {split: run} overrides]); comparisons as (label_a, label_b),
# reported as b vs a (difference = b - a).
REPORTS = {
    "baseline": {
        "title": "Phase 2 baseline",
        "models": [(BASE, "base"), (TEACHER, "teacher")],
        "comparisons": [(BASE, TEACHER)],
        "notes": [],
    },  # optional "reproducibility": (run_a, run_b), two runs of the same model
    "final": {
        "title": "Final results",
        # base test: the re-run on the same Kaggle T4 as the fine-tuned runs (Phase 2 ran on Colab).
        "models": [(BASE, "base", {"test": "base_test_kaggle"}), (FT_A, "ftA"), (FT_B, "ftB"), (FT_C, "ftC"),
                   (TEACHER, "teacher")],
        "comparisons": [(BASE, FT_B), (FT_B, TEACHER), (FT_C, FT_B), (FT_A, FT_B)],
        "notes": [
            "Fine-tuned dev numbers are the training-time checkpoint evaluations (4-bit base, batched "
            "generation) that chose each checkpoint, so they are biased upward and carry no cost or latency.",
            "Fine-tuned test runs load the base in fp16 with the LoRA adapter unmerged, which adds latency; "
            "merging the adapter for deployment should remove most of it (not measured).",
        ],
        "reproducibility": ("base_test", "base_test_kaggle"),
    },
    "followup": {
        "title": "Follow-up: 3B base model",
        "models": [(FT_B, "ftB"), (FT_B3B, "ftB3B"), (TEACHER, "teacher")],
        "comparisons": [(FT_B, FT_B3B), (FT_B3B, TEACHER)],
        "notes": [
            "B3B was trained and tested after the Phase 5 results were known, so it is reported here as a "
            "follow-up; run B stays the main result. Same training data and settings as B, base model "
            "Qwen2.5-Coder-3B-Instruct, checkpoint chosen on dev by the same rule (see DECISIONS.md).",
            "Fine-tuned dev numbers are the training-time checkpoint evaluations that chose each checkpoint, "
            "so they are biased upward and carry no cost or latency.",
        ],
    },
}


def _runs(entry: tuple) -> dict[str, str]:
    prefix, overrides = entry[1], (entry[2] if len(entry) > 2 else {})
    return {s: overrides.get(s, f"{prefix}_{s}") for s in ("test", "dev")}


def _read(run: str) -> tuple[list[dict], list[dict], dict]:
    scored = [json.loads(l) for l in (PRED_DIR / f"{run}.scored.jsonl").read_text().splitlines() if l.strip()]
    preds = [json.loads(l) for l in (PRED_DIR / f"{run}.jsonl").read_text().splitlines() if l.strip()]
    meta = json.loads((PRED_DIR / f"{run}.meta.json").read_text())
    return scored, preds, meta


def _prop(rows: list[dict], pred) -> dict:
    p = wilson(sum(pred(r) for r in rows), len(rows))
    return {"k": p.k, "n": p.n, "p": p.p, "lo": p.lo, "hi": p.hi, "fmt": p.fmt()}


def _cost_per_1k(preds: list[dict], meta: dict, prices: dict) -> dict | None:
    n = len(preds)
    if meta["backend"] != "anthropic" and "wall_clock_s" not in meta:
        return None  # training-time checkpoint eval: no comparable timing
    if meta["backend"] == "anthropic":
        price = prices["api"][meta["model"]]
        tin = sum(p["input_tokens"] for p in preds)
        tout = sum(p["output_tokens"] for p in preds)
        usd = (tin * price["input_usd_per_mtok"] + tout * price["output_usd_per_mtok"]) / 1e6
        return {"usd": usd / n * 1000, "basis": f"{tin} in + {tout} out tokens at list price ({prices['date']})"}
    gpu = prices["gpu"][meta["hardware"]]
    usd = gpu["usd_per_hour"] * meta["wall_clock_s"] / 3600
    return {"usd": usd / n * 1000,
            "basis": f"{meta['hardware']} at ${gpu['usd_per_hour']}/hr x {meta['wall_clock_s']}s ({prices['date']})"}


def model_summary(run: str, prices: dict) -> dict:
    scored, preds, meta = _read(run)
    correct = lambda r: r["outcome"] == "correct"  # noqa: E731
    out = {
        "run": run, "model": meta["model"], "split": meta["split"], "n": len(scored),
        "prompt_hash": meta.get("prompt_hash"), "hardware": meta.get("hardware", "Anthropic API"),
        "date": meta["date"],
        "accuracy": _prop(scored, correct),
        "syntax_valid": _prop(scored, lambda r: r["outcome"] != "parse_error"),
        "outcomes": {o: c for o, c in Counter(r["outcome"] for r in scored).items()},
        "cost_per_1k": _cost_per_1k(preds, meta, prices),
        "latency": vars(latency_summary([p["latency_s"] for p in preds if p["latency_s"] is not None]))
        if "wall_clock_s" in meta or meta["backend"] == "anthropic" else None,
        "by_tag": {t: _prop([r for r in scored if t in r["tags"]], correct) for t in CORE_TAGS},
    }
    axes = {r.get("axis") for r in scored} - {None}
    out["by_axis"] = {a: _prop([r for r in scored if r.get("axis") == a], correct) for a in sorted(axes)}
    return out


def compare(run_a: str, run_b: str) -> dict:
    a = {r["id"]: r["outcome"] == "correct" for r in _read(run_a)[0]}
    b = {r["id"]: r["outcome"] == "correct" for r in _read(run_b)[0]}
    ids = sorted(a)
    xa, xb = [a[i] for i in ids], [b[i] for i in ids]
    boot, mc = paired_bootstrap(xa, xb), mcnemar(xa, xb)
    return {"n": len(ids), "diff": boot.diff, "ci": [boot.lo, boot.hi], "bootstrap_p": boot.p_value,
            "resamples": boot.resamples, "only_a": mc.only_a, "only_b": mc.only_b, "mcnemar_p": mc.p_value}


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}"


def _p(x: float) -> str:
    return "<0.0001" if x < 1e-4 else f"{x:.4f}"


def render(name: str, data: dict) -> str:
    spec = REPORTS[name]
    lines = [f"# {spec['title']}", "",
             f"Generated by `python -m eval.report {name}` from `results/predictions/`; do not edit by hand.", ""]
    for split in ("test", "dev"):
        models = [(m[0], data["models"][m[0]][split]) for m in spec["models"] if split in data["models"][m[0]]]
        if not models:
            continue
        n = models[0][1]["n"]
        lines += [f"## {split.capitalize()} set (n={n})", "",
                  "| Metric | " + " | ".join(label for label, _ in models) + " |",
                  "|---|" + "---|" * len(models)]
        rows = [
            ("Execution accuracy (95% CI)", lambda m: m["accuracy"]["fmt"]),
            ("Syntax-valid rate (95% CI)", lambda m: m["syntax_valid"]["fmt"]),
            ("Failures: parse / exec / empty / labels / values",
             lambda m: " / ".join(str(m["outcomes"].get(o, 0)) for o in OUTCOMES[:5])),
            ("Cost per 1,000 queries", lambda m: f"${m['cost_per_1k']['usd']:.3f}" if m["cost_per_1k"] else "n/a"),
            ("Latency p50 / p90", lambda m: f"{m['latency']['p50']:.2f}s / {m['latency']['p90']:.2f}s"
             if m["latency"] else "n/a"),
        ]
        if split == "test":
            rows.insert(1, ("  in-schema accuracy", lambda m: m["by_axis"]["in_schema"]["fmt"]))
            rows.insert(2, ("  unseen-schema accuracy", lambda m: m["by_axis"]["unseen_schema"]["fmt"]))
        for title, fn in rows:
            lines.append(f"| {title} | " + " | ".join(fn(m) for _, m in models) + " |")
        lines.append("")

        if split == "test":
            lines += ["### Accuracy by tag (test)", "",
                      "| Tag | " + " | ".join(label for label, _ in models) + " |",
                      "|---|" + "---|" * len(models)]
            for tag in CORE_TAGS:
                cells = [f"{m['by_tag'][tag]['fmt']} (n={m['by_tag'][tag]['n']})" for _, m in models]
                lines.append(f"| {tag} | " + " | ".join(cells) + " |")
            lines.append("")

    if data["comparisons"]:
        lines += ["## Paired comparisons (test)", "",
                  "Same questions for both models: paired bootstrap over questions (95% percentile CI) "
                  "and exact McNemar test.", "",
                  "| Comparison | Accuracy difference [95% CI] (pp) | Bootstrap p | Only A / only B correct | McNemar p |",
                  "|---|---|---|---|---|"]
        for c in data["comparisons"]:
            lines.append(f"| {c['b']} vs {c['a']} | {_pct(c['diff'])} [{_pct(c['ci'][0])}, {_pct(c['ci'][1])}] "
                         f"| {_p(c['bootstrap_p'])} | {c['only_a']} / {c['only_b']} | {_p(c['mcnemar_p'])} |")
        lines.append("")

    lines += ["## Notes", ""]
    for entry in spec["models"]:
        for split, m in data["models"][entry[0]].items():
            basis = m["cost_per_1k"]["basis"] if m["cost_per_1k"] else "n/a"
            lines.append(f"- **{entry[0]}, {split}:** run `{m['run']}`, {m['hardware']}, {m['date']}, "
                         f"prompt `{m['prompt_hash']}`. Cost basis: {basis}.")
    lines += [f"- {n}" for n in spec["notes"]]
    if "reproducibility" in data:
        r = data["reproducibility"]
        lines.append(f"- Reproducibility: `{r['b']}` matches `{r['a']}` on {r['same_outcome']}/{r['n']} outcomes "
                     f"({r['same_output']}/{r['n']} identical outputs).")
    lines += [
        "- GPU cost uses the GPU-only on-demand rate from `results/prices.json`; it excludes the host VM. "
        "Teacher latency includes network round-trip and was measured with 4 concurrent requests.",
        "- Small models decode greedily. The teacher runs at API-default sampling (Sonnet 5.5 rejects "
        "temperature 0), so its runs are not bit-for-bit repeatable.",
        f"- With n≈{data['models'][spec['models'][0][0]].get('test', {}).get('n', 'n/a')}, "
        "intervals are wide (about ±6.5 pp near 70%); small differences between models are not significant.",
    ]
    return "\n".join(lines) + "\n"


def build(name: str) -> dict:
    spec, prices = REPORTS[name], json.loads(PRICES.read_text())
    data = {"name": name, "prices": prices, "models": {}, "comparisons": []}
    runs = {m[0]: _runs(m) for m in spec["models"]}
    for label, by_split in runs.items():
        data["models"][label] = {s: model_summary(r, prices) for s, r in by_split.items()
                                 if (PRED_DIR / f"{r}.scored.jsonl").exists()}
    for a, b in spec["comparisons"]:
        data["comparisons"].append({"a": a, "b": b, **compare(runs[a]["test"], runs[b]["test"])})
    if "reproducibility" in spec:
        a, b = spec["reproducibility"]
        (sa, pa, _), (sb, pb, _) = _read(a), _read(b)
        oa, ob = {r["id"]: r["outcome"] for r in sa}, {r["id"]: r["outcome"] for r in sb}
        ra, rb = {p["id"]: p["raw"] for p in pa}, {p["id"]: p["raw"] for p in pb}
        data["reproducibility"] = {"a": a, "b": b, "n": len(oa), "same_outcome": sum(oa[i] == ob[i] for i in oa),
                                   "same_output": sum(ra[i] == rb[i] for i in ra)}
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", choices=sorted(REPORTS))
    a = ap.parse_args()
    data = build(a.name)
    (RESULTS / f"{a.name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    table = render(a.name, data)
    (RESULTS / f"{a.name}_table.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
