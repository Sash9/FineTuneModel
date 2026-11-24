"""Prediction files: one JSONL record per question plus a .meta.json describing the run.

results/predictions/<run>.jsonl       {id, raw, parsed, input_tokens, output_tokens, latency_s, error}
results/predictions/<run>.meta.json   {run, model, backend, split, prompt_hash, date, settings, hardware, ...}
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "predictions"


def write_run(run: str, records: list[dict], meta: dict, pred_dir: Path = PRED_DIR) -> Path:
    pred_dir.mkdir(parents=True, exist_ok=True)
    path = pred_dir / f"{run}.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(records, key=lambda r: r["id"])))
    (pred_dir / f"{run}.meta.json").write_text(json.dumps({"run": run, **meta}, indent=2, sort_keys=True) + "\n")
    return path


def read_run(run: str, pred_dir: Path = PRED_DIR) -> tuple[list[dict], dict]:
    records = [json.loads(l) for l in (pred_dir / f"{run}.jsonl").read_text().splitlines() if l.strip()]
    meta = json.loads((pred_dir / f"{run}.meta.json").read_text())
    return records, meta
