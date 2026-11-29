"""Stage the Phase 5 test run: one zip to add to a private Kaggle dataset.

    python -m eval.stage_kaggle

Writes train/runs/phase5_upload.zip (gitignored) containing
  prompts_test.jsonl         frozen test prompts (export is logged in results/test_runs.log)
  adapters/ft<RUN>/          the dev-chosen adapter of each run (config + weights)
  adapters.json              {"ft<RUN>": "train/runs/run_<RUN>/step-<n>"}, recorded in each run's metadata
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from eval.export_prompts import export

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "train" / "runs"
OUT = RUNS_DIR / "phase5_upload.zip"
RUNS = ("A", "B", "C")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def chosen_adapters(runs_dir: Path = RUNS_DIR) -> dict[str, Path]:
    out = {}
    for run in RUNS:
        sel = json.loads((runs_dir / f"run_{run}" / "selection.json").read_text())
        d = runs_dir / f"run_{run}" / sel["chosen"]
        missing = [f for f in ADAPTER_FILES if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"{d} lacks {missing}: unzip run_{run}.zip (python -m train.select {run})")
        out[f"ft{run}"] = d
    return out


def stage(out: Path = OUT, runs_dir: Path = RUNS_DIR) -> Path:
    adapters = chosen_adapters(runs_dir)
    prompts = export("test", "phase 5 final test: prompts for fine-tuned runs A, B, C (+ base re-run)")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # safetensors don't compress
        z.write(prompts, "prompts_test.jsonl")
        for name, d in adapters.items():
            for f in ADAPTER_FILES:
                z.write(d / f, f"adapters/{name}/{f}")
        z.writestr("adapters.json", json.dumps({k: str(v.relative_to(ROOT)) for k, v in adapters.items()},
                                               indent=2, sort_keys=True) + "\n")
    return out


def main() -> None:
    path = stage()
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
