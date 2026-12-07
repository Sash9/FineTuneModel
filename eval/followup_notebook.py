"""Build notebooks/run_followup_kaggle.ipynb: answer the test prompts with follow-up runs on Kaggle.

    python -m eval.followup_notebook B3B

No new upload. The notebook reads the frozen test prompts from the Phase 5 dataset
(phase5_upload.zip) and each adapter from the Kaggle training notebook's own output
(run_<RUN>.zip). It checks the prompt hash and the adapter checksum against this repo
before generating. Building it logs the test-set use in results/test_runs.log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from eval.data import load_split
from eval.make_notebook import SOURCE, _code, _md
from eval.prompt import prompt_hash

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "train" / "runs"
NOTEBOOK = ROOT / "notebooks" / "run_followup_kaggle.ipynb"


def run_config(run: str, runs_dir: Path = RUNS_DIR) -> dict:
    d = runs_dir / f"run_{run}"
    chosen = json.loads((d / "selection.json").read_text())["chosen"]
    weights = d / chosen / "adapter_model.safetensors"
    if not weights.exists():
        raise FileNotFoundError(f"{weights} missing: run python -m train.select {run}")
    return {"model": json.loads((d / "train_meta.json").read_text())["config"]["model"],
            "dir": f"run_{run}", "step": chosen, "adapter": f"train/runs/run_{run}/{chosen}",
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}


def build(runs: dict[str, dict], n_test: int) -> dict:
    cells = [
        _md("""
# Follow-up: answer the test prompts with follow-up runs (Kaggle)

Greedy decoding with the same runner as Phase 5. Scoring happens locally, not here. Nothing new to upload.

1. **Add Input → Your Work → Datasets:** the Phase 5 dataset (holds `phase5_upload.zip` / `prompts_test.jsonl`).
2. **Add Input → Your Work → Notebooks:** the training notebook whose output has `run_<RUN>.zip`.
3. **Accelerator → GPU T4 x2** (one is used), **Internet → on**.
4. **Save Version → Save & Run All (Commit)**. From the version's **Output**, download
   `followup_test_predictions.zip` and put it in `results/predictions/`.
"""),
        _md("## 1. Check the GPU"),
        _code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        _md("## 2. Settings (written by `python -m eval.followup_notebook`)"),
        _code(f"RUNS = {json.dumps(runs, indent=1)}\nPROMPT_HASH = {prompt_hash()!r}\nN_TEST = {n_test}"),
        _md("## 3. Install dependencies (same versions as Phase 5)"),
        _code("!pip install -q -U accelerate transformers==5.24.0 peft==0.22.0"),
        _md("## 4. Find and check the inputs"),
        _code("""
import glob, hashlib, json, os, zipfile

def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None

PROMPTS = find("prompts_test.jsonl")
if PROMPTS is None:  # dataset kept the zip as is
    z = find("phase5_upload.zip")
    assert z, "test prompts not found: add the Phase 5 dataset (Add Input -> Datasets)"
    PROMPTS = zipfile.ZipFile(z).extract("prompts_test.jsonl", "/tmp/phase5")
header = json.loads(open(PROMPTS).readline())
assert header == {"split": "test", "prompt_hash": PROMPT_HASH, "n": N_TEST}, f"wrong prompts file: {header}"

ADAPTERS = {}
for run, c in RUNS.items():
    weights = find(f"{c['dir']}/{c['step']}/adapter_model.safetensors")
    if weights is None:  # notebook output kept the zip as is
        z = find(f"{c['dir']}.zip")
        assert z, f"{c['dir']}.zip not found: add the training notebook's output (Add Input -> Notebooks)"
        zipfile.ZipFile(z).extractall("/tmp/runs")
        weights = f"/tmp/runs/{c['dir']}/{c['step']}/adapter_model.safetensors"
    got = hashlib.sha256(open(weights, "rb").read()).hexdigest()
    assert got == c["sha256"], f"{run}: adapter differs from the repo's copy ({got[:12]} != {c['sha256'][:12]})"
    ADAPTERS[run] = os.path.dirname(weights)
print(PROMPTS, ADAPTERS)
"""),
        _md("## 5. Generation code (copied verbatim from `eval/run_hf.py`)"),
        _code("%%writefile run_hf.py\n" + SOURCE.read_text()),
        _md("## 6. Generate, then zip the predictions"),
        _code("""
OUT = "followup_test_predictions"
os.makedirs(OUT, exist_ok=True)
for run, c in RUNS.items():
    name, model, adapter = f"{run}_test", c["model"], ADAPTERS[run]
    !python run_hf.py --prompts {PROMPTS} --out {OUT}/{name} --model {model} --adapter {adapter}
    meta_path = f"{OUT}/{name}.meta.json"
    assert os.path.exists(meta_path), f"{run} failed: see the log above"
    meta = json.load(open(meta_path))
    meta["adapter"] = c["adapter"]  # repo path of the adapter, not the Kaggle mount
    json.dump(meta, open(meta_path, "w"), indent=2, sort_keys=True)

import shutil
shutil.make_archive(OUT, "zip", ".", OUT)
print(sorted(os.listdir(OUT)))
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", choices=["B3B", "B3ep"])
    a = ap.parse_args()
    runs = {f"ft{r}": run_config(r) for r in a.runs}
    n_test = len(load_split("test", f"follow-up test: prompts for {', '.join(runs)} (reused from Phase 5 upload)"))
    NOTEBOOK.write_text(json.dumps(build(runs, n_test), indent=1) + "\n")
    print(f"wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
