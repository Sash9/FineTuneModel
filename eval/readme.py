"""Fill the generated sections of README.md from results/ (no number in them is typed by hand).

    python -m eval.readme           # rewrite README.md between the GENERATED markers
    python -m eval.readme --check   # exit 1 if README.md is out of date

Each section sits between `<!-- GENERATED:<name> -->` and `<!-- /GENERATED:<name> -->`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from eval.cost_latency import break_even
from eval.report import BASE, FT_A, FT_B, FT_B3B, FT_C, TEACHER

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "results"
SHORT = {BASE: "Base Qwen2.5-Coder-1.5B-Instruct", FT_A: "Fine-tuned A (1k filtered)",
         FT_B: "**Fine-tuned B (4.5k filtered)**", FT_C: "Fine-tuned C (4.5k unfiltered)",
         TEACHER: "Teacher (Claude Sonnet 5.5)"}


def _lines(path: Path) -> int:
    return sum(1 for l in path.read_text().splitlines() if l.strip())


def _pp(x: float) -> str:
    return f"{100 * x:+.1f}"


def _p(x: float) -> str:
    return "<0.0001" if x < 1e-4 else f"{x:.2f}"


def results_section(final: dict) -> str:
    m = {label: d["test"] for label, d in final["models"].items()}
    n = m[TEACHER]["n"]
    axes = {a: m[TEACHER]["by_axis"][a]["n"] for a in ("in_schema", "unseen_schema")}
    lines = [f"Test set: {n} hand-written questions over 10 synthetic services; {axes['unseen_schema']} of them are "
             "on 2 services held out of training entirely. A query counts as correct when it returns the same result "
             "as the gold query on sample data in a real Prometheus.", "",
             "| Model | Execution accuracy (95% CI) | Trained services | Held-out services | Syntax-valid | "
             "Cost / 1k queries | Latency p50 |",
             "|---|---|---|---|---|---|---|"]
    for label in (BASE, FT_A, FT_B, FT_C, TEACHER):
        x = m[label]
        lines.append(f"| {SHORT[label]} | {x['accuracy']['fmt']} | {x['by_axis']['in_schema']['fmt']} | "
                     f"{x['by_axis']['unseen_schema']['fmt']} | {100 * x['syntax_valid']['p']:.1f}% | "
                     f"${x['cost_per_1k']['usd']:.3f} | {x['latency']['p50']:.2f}s |")

    comps = {(c["a"], c["b"]): c for c in final["comparisons"]}
    base, b, a_, c_, t = (m[k]["accuracy"]["p"] for k in (BASE, FT_B, FT_A, FT_C, TEACHER))
    vs_base, vs_t, vs_c, vs_a = comps[(BASE, FT_B)], comps[(FT_B, TEACHER)], comps[(FT_C, FT_B)], comps[(FT_A, FT_B)]
    be = break_even(final)
    filtered, unfiltered = _lines(ROOT / "data/train/filtered.jsonl"), _lines(ROOT / "data/train/unfiltered.jsonl")
    lines += ["",
              f"Fine-tuning on {filtered:,} teacher-written, verified examples (run B) raised execution accuracy "
              f"from {100 * base:.1f}% to {100 * b:.1f}% ({_pp(vs_base['diff'])} pp, 95% CI "
              f"[{_pp(vs_base['ci'][0])}, {_pp(vs_base['ci'][1])}]), closing "
              f"{100 * (b - base) / (t - base):.0f}% of the gap to the teacher at "
              f"1/{be['teacher_per_1k'] / be['small_per_1k']:.0f} of its cost per query. The teacher is still "
              f"{_pp(vs_t['diff'])[1:]} pp ahead (CI [{_pp(vs_t['ci'][0])}, {_pp(vs_t['ci'][1])}]), and most of "
              f"that gap is on the held-out services ({100 * m[FT_B]['by_axis']['unseen_schema']['p']:.0f}% vs "
              f"{100 * m[TEACHER]['by_axis']['unseen_schema']['p']:.0f}%). More data helped: B beats A (1,000 "
              f"examples) by {_pp(vs_a['diff'])} pp (McNemar p {_p(vs_a['mcnemar_p'])}). Filtering did not "
              f"measurably help: B vs C (the same number of examples, drawn from {unfiltered:,} that skipped the "
              f"execution filters) is "
              f"{_pp(vs_c['diff'])} pp, CI [{_pp(vs_c['ci'][0])}, {_pp(vs_c['ci'][1])}], McNemar p "
              f"{_p(vs_c['mcnemar_p'])}.", "",
              "| Paired comparison (same questions) | Difference (pp) [95% CI] | McNemar p |", "|---|---|---|"]
    for (a, bb), c in comps.items():
        lines.append(f"| {SHORT[bb].strip('*')} vs {SHORT[a].strip('*')} | {_pp(c['diff'])} "
                     f"[{_pp(c['ci'][0])}, {_pp(c['ci'][1])}] | {_p(c['mcnemar_p'])} |")
    lines += ["",
              f"One-time cost of run B: ${be['data_usd']:.2f} of teacher API calls for training data plus "
              f"{be['train_hours']:.1f} GPU hours on a free T4 (${be['train_usd']:.2f} at list price). Against the "
              f"teacher's list price it pays for itself after about {be['queries']:,.0f} queries.", "",
              "Full tables: [final](results/final_table.md) · [errors](results/error_analysis.md) · "
              "[cost and latency](results/cost_latency.md) · [baseline](results/baseline_table.md) · "
              "[training data funnel](results/data_funnel.md) · [compute log](results/compute_log.md)."]
    return "\n".join(lines)


def followup_section(followup: dict) -> str:
    m = {label: d for label, d in followup["models"].items()}
    b, x, t = (m[k]["test"] for k in (FT_B, FT_B3B, TEACHER))
    comps = {(c["a"], c["b"]): c for c in followup["comparisons"]}
    up, gap = comps[(FT_B, FT_B3B)], comps[(FT_B3B, TEACHER)]
    lines = ["Run B3B uses B's training data and settings on the 3B model (Qwen2.5-Coder-3B-Instruct). It was "
             "trained and tested after the results above were known, so it is reported separately and B stays the "
             "main result. Its checkpoint was chosen on dev "
             f"({100 * m[FT_B3B]['dev']['accuracy']['p']:.1f}% vs B's {100 * m[FT_B]['dev']['accuracy']['p']:.1f}%).",
             "",
             "| Model | Execution accuracy (95% CI) | Trained services | Held-out services | Syntax-valid | "
             "Cost / 1k queries | Latency p50 |",
             "|---|---|---|---|---|---|---|"]
    for label, short in ((FT_B, "Fine-tuned B (1.5B)"), (FT_B3B, "**Follow-up B3B (3B)**"), (TEACHER, SHORT[TEACHER])):
        y = m[label]["test"]
        lines.append(f"| {short} | {y['accuracy']['fmt']} | {y['by_axis']['in_schema']['fmt']} | "
                     f"{y['by_axis']['unseen_schema']['fmt']} | {100 * y['syntax_valid']['p']:.1f}% | "
                     f"${y['cost_per_1k']['usd']:.3f} | {y['latency']['p50']:.2f}s |")
    lines += ["",
              f"The 3B model scores {100 * x['accuracy']['p']:.1f}% vs B's {100 * b['accuracy']['p']:.1f}% "
              f"({_pp(up['diff'])} pp, CI [{_pp(up['ci'][0])}, {_pp(up['ci'][1])}], McNemar p "
              f"{_p(up['mcnemar_p'])}), at {x['cost_per_1k']['usd'] / b['cost_per_1k']['usd']:.1f}x B's cost per "
              f"query. The gain is on the trained services "
              f"({100 * b['by_axis']['in_schema']['p']:.0f}% → {100 * x['by_axis']['in_schema']['p']:.0f}%); on the "
              f"held-out services it is {100 * b['by_axis']['unseen_schema']['p']:.0f}% → "
              f"{100 * x['by_axis']['unseen_schema']['p']:.0f}%. The teacher is still {_pp(gap['diff'])[1:]} pp "
              f"ahead (CI [{_pp(gap['ci'][0])}, {_pp(gap['ci'][1])}]). Check the 3B model's license before reusing "
              "its adapter. Full table: [follow-up](results/followup_table.md)."]
    return "\n".join(lines)


SECTIONS = {"results": ("final", results_section), "followup": ("followup", followup_section)}


def render(text: str, data: dict[str, dict]) -> str:
    for name, (source, fn) in SECTIONS.items():
        pat = re.compile(rf"(<!-- GENERATED:{name} -->\n)(?:.*?\n)?(<!-- /GENERATED:{name} -->)", re.S)
        if not pat.search(text):
            raise ValueError(f"README.md lacks the GENERATED:{name} markers")
        body = fn(data[source])
        text = pat.sub(lambda mt: mt.group(1) + body + "\n" + mt.group(2), text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data = {src: json.loads((RESULTS / f"{src}.json").read_text()) for src, _ in SECTIONS.values()}
    old = README.read_text()
    new = render(old, data)
    if a.check:
        if new != old:
            sys.exit("README.md is out of date: run python -m eval.readme")
        print("README.md is up to date")
        return
    README.write_text(new)
    print(f"wrote {README}")


if __name__ == "__main__":
    main()
