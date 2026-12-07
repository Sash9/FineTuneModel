"""Build the training notebooks from train/train_lora.py (embedded verbatim).

- notebooks/train_lora.ipynb         Google Colab: upload files, download a zip
- notebooks/train_lora_kaggle.ipynb  Kaggle: inputs from a private dataset, runs as a background commit

    python -m train.make_notebook
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.make_notebook import _code, _md

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "train" / "train_lora.py"
NOTEBOOK = ROOT / "notebooks" / "train_lora.ipynb"
KAGGLE_NOTEBOOK = ROOT / "notebooks" / "train_lora_kaggle.ipynb"


def build() -> dict:
    cells = [
        _md("""
# Fine-tune the small model (QLoRA) for one run

1. **Runtime → Change runtime type → T4 GPU**, then set `RUN` below (`"A"`, `"B"` or `"C"`).
2. **Runtime → Run all.** When asked, upload **both** `train_<RUN>.jsonl` (from `train/data/`) and
   `prompts_dev.jsonl` (from `results/colab/`). Select both in the same file dialog.
3. At the end `run_<RUN>.zip` downloads. Put it in `train/runs/` in the repo.

Rough time on a free T4: A ≈ 20–30 min, B and C ≈ 1–2 h each. Keep the tab open; if Colab
disconnects, re-run from the top (set `SAVE_TO_DRIVE = True` to keep checkpoints on Google Drive).
"""),
        _md("## 1. Check the GPU"),
        _code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        _md("## 2. Settings\n\nOnly `RUN` changes between runs; the training config is fixed in the script."),
        _code("""
RUN = "A"               # "A", "B" or "C"
SAVE_TO_DRIVE = False   # True: write outputs to Google Drive so a disconnect doesn't lose them
"""),
        _md("## 3. Install dependencies"),
        _code("!pip install -q -U transformers accelerate peft bitsandbytes"),
        _md("## 4. Upload the training set and the dev prompts"),
        _code("""
from google.colab import files
uploaded = files.upload()
assert f"train_{RUN}.jsonl" in uploaded, f"upload train_{RUN}.jsonl"
assert "prompts_dev.jsonl" in uploaded, "upload prompts_dev.jsonl"
OUT = f"run_{RUN}"
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = f"/content/drive/MyDrive/promql-distill/run_{RUN}"
print("output:", OUT)
"""),
        _md("## 5. Training code (copied verbatim from `train/train_lora.py`)"),
        _code("%%writefile train_lora.py\n" + SOURCE.read_text()),
        _md("## 6. Train"),
        _code('!python train_lora.py --train train_{RUN}.jsonl --dev prompts_dev.jsonl --out {OUT} --label "run {RUN}"'),
        _md("## 7. Download the results (adapters, dev answers, logs)"),
        _code("""
!cd "$(dirname {OUT})" && zip -qr /content/run_{RUN}.zip "$(basename {OUT})" -x "*/trainer/*"
files.download(f"/content/run_{RUN}.zip")
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def build_kaggle() -> dict:
    cells = [
        _md("""
# Fine-tune the small model (QLoRA) on Kaggle

1. Add the private dataset holding `train_B.jsonl`, `train_C.jsonl` and `prompts_dev.jsonl`
   (**Add Input → Your Work → Datasets**).
2. **Settings → Accelerator → GPU T4 x2** and **Internet → on**. Only one GPU is used.
3. **Save Version → Save & Run All (Commit)**. It runs in the background (up to 12 h); the tab can be closed.
4. When it finishes, open the version's **Output** and download `run_<RUN>.zip` for each run.
   Put them in `train/runs/` in the repo.
"""),
        _md("## 1. Check the GPU"),
        _code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        _md("## 2. Settings\n\nRuns train one after another; the training config is fixed in the script."),
        _code('# run name -> (training set "A"/"B"/"C", extra train_lora.py flags)\n'
              '# Phase 4 used {"A": ("A", ""), "B": ("B", ""), "C": ("C", "")}.\n'
              '# Follow-up B3ep was ("B", "--epochs 3").\n'
              'RUNS = {"B3B": ("B", "--model Qwen/Qwen2.5-Coder-3B-Instruct")}'),
        _md("## 3. Install dependencies"),
        _code("!pip install -q -U transformers accelerate peft bitsandbytes"),
        _md("## 4. Find the input files"),
        _code("""
import glob

def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"{name} not found under /kaggle/input: add the dataset (Add Input)"
    return hits[0]

DEV = find("prompts_dev.jsonl")
TRAIN = {r: find(f"train_{s}.jsonl") for r, (s, _) in RUNS.items()}
print(DEV, TRAIN)
"""),
        _md("## 5. Training code (copied verbatim from `train/train_lora.py`)"),
        _code("%%writefile train_lora.py\n" + SOURCE.read_text()),
        _md("## 6. Train each run, then zip its outputs\n\n"
            "`CUDA_VISIBLE_DEVICES=0`: with two GPUs visible, Trainer would wrap the 4-bit model in DataParallel."),
        _code("""
import os, shutil

for r, (_, extra) in RUNS.items():
    path = TRAIN[r]
    !CUDA_VISIBLE_DEVICES=0 python train_lora.py --train {path} --dev {DEV} --out run_{r} --label "run {r}" {extra}
    assert os.path.exists(f"run_{r}/train_meta.json"), f"run {r} failed: see the log above"
    shutil.rmtree(f"run_{r}/trainer", ignore_errors=True)
    shutil.make_archive(f"run_{r}", "zip", ".", f"run_{r}")
    shutil.rmtree(f"run_{r}")
    print(f"wrote run_{r}.zip")
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    for path, nb in ((NOTEBOOK, build()), (KAGGLE_NOTEBOOK, build_kaggle())):
        path.write_text(json.dumps(nb, indent=1) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
