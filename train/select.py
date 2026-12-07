"""Choose a run's checkpoint on the dev set, and log its compute.

    python -m train.select A        # reads train/runs/run_A.zip (or an unzipped train/runs/run_A/)

Scores every step-<n>/dev_predictions.jsonl with the verifier, picks the highest
dev accuracy (ties go to the earlier step), copies the chosen dev predictions to
results/predictions/<run>_dev.*, writes train/runs/run_<RUN>/selection.json, and
appends the run to results/compute_log.md. The test set is not touched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from eval.data import load_split
from eval.predictions import PRED_DIR
from eval.score import score_records
from verifier.compare import Verifier
from verifier.prom import PromPool

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(__file__).resolve().parent / "runs"
COMPUTE_LOG = ROOT / "results" / "compute_log.md"
PRICES = ROOT / "results" / "prices.json"


def unpack(run: str, runs_dir: Path = RUNS) -> Path:
    d = runs_dir / f"run_{run}"
    z = runs_dir / f"run_{run}.zip"
    if not d.exists() and z.exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(runs_dir)
    if not (d / "train_meta.json").exists():
        raise FileNotFoundError(f"put run_{run}.zip (from the notebook) in {runs_dir}")
    return d


def select(run: str, run_dir: Path, verifier: Verifier) -> dict:
    dev = load_split("dev")
    steps = []
    for step_dir in sorted(run_dir.glob("step-*"), key=lambda p: int(p.name.split("-")[1])):
        preds = [json.loads(l) for l in (step_dir / "dev_predictions.jsonl").read_text().splitlines() if l.strip()]
        rows = score_records(dev, preds, verifier)
        correct = sum(r["outcome"] == "correct" for r in rows)
        steps.append({"step": int(step_dir.name.split("-")[1]), "dir": step_dir.name,
                      "dev_correct": correct, "dev_n": len(rows), "dev_accuracy": correct / len(rows)})
    best = max(steps, key=lambda s: (s["dev_correct"], -s["step"]))
    meta = json.loads((run_dir / "train_meta.json").read_text())
    selection = {"run": run, "chosen": best["dir"], "chosen_step": best["step"], "steps": steps,
                 "train_sha256": meta["train_sha256"], "hardware": meta["hardware"],
                 "wall_clock_s": meta["wall_clock_s"], "rule": "highest dev accuracy; ties -> earlier step"}
    (run_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return selection


def export_dev_predictions(run: str, run_dir: Path, chosen: str) -> None:
    name = f"ft{run}_dev"
    src = run_dir / chosen
    shutil.copy(src / "dev_predictions.jsonl", PRED_DIR / f"{name}.jsonl")
    meta = json.loads((src / "dev_predictions.meta.json").read_text())
    meta.update({"run": name, "adapter": f"train/runs/run_{run}/{chosen}"})
    (PRED_DIR / f"{name}.meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def log_compute(run: str, selection: dict, provider: str) -> None:
    hours = selection["wall_clock_s"] / 3600
    rate = json.loads(PRICES.read_text())["gpu"].get(selection["hardware"], {}).get("usd_per_hour")
    ref = f"${rate * hours:.2f} at ${rate}/hr list" if rate else "n/a"
    lines = COMPUTE_LOG.read_text().splitlines()
    lines = [l for l in lines if not l.startswith(f"| run {run} |")]  # re-running replaces the row
    lines.append(f"| run {run} | {provider} | {selection['hardware']} | {hours:.2f} | $0.00 | $0.00 "
                 f"| reference cost {ref} |")
    COMPUTE_LOG.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", choices=["A", "B", "C", "B3ep", "B3B"])
    ap.add_argument("--provider", default="Google Colab (free tier)", help="where it trained, for the compute log")
    a = ap.parse_args()
    run_dir = unpack(a.run)
    with PromPool() as pool:
        sel = select(a.run, run_dir, Verifier(pool))
    export_dev_predictions(a.run, run_dir, sel["chosen"])
    log_compute(a.run, sel, a.provider)
    for s in sel["steps"]:
        mark = "  <- chosen" if s["dir"] == sel["chosen"] else ""
        print(f"{s['dir']:>10}: dev {s['dev_correct']}/{s['dev_n']} ({100 * s['dev_accuracy']:.1f}%){mark}")


if __name__ == "__main__":
    main()
