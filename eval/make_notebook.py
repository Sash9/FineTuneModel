"""Build notebooks/run_small_model.ipynb (Colab) and run_small_model_kaggle.ipynb from eval/run_hf.py.

The notebook embeds run_hf.py verbatim (via %%writefile), so Colab runs exactly
the code in this repo without cloning it. Rebuild after editing run_hf.py:

    python -m eval.make_notebook
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "eval" / "run_hf.py"
NOTEBOOK = ROOT / "notebooks" / "run_small_model.ipynb"
KAGGLE_NOTEBOOK = ROOT / "notebooks" / "run_small_model_kaggle.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def build() -> dict:
    cells = [
        _md("""
# Run the small model on a split

Generates answers for one split with greedy decoding and saves raw outputs and
per-question timings. Scoring happens locally, not here.

1. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
2. When asked, upload `prompts_<split>.jsonl` (from `results/colab/` in the repo).
3. Two files download at the end: `<run>.jsonl` and `<run>.meta.json`.
   Put both in `results/predictions/` in the repo.
"""),
        _md("## 1. Check the GPU"),
        _code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        _md("## 2. Settings\n\n`RUN` names the output files. Set `ADAPTER` to a Hugging Face repo or local path for a fine-tuned run."),
        _code("""
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ADAPTER = None          # e.g. "your-name/promql-qwen-lora" for fine-tuned runs
RUN = "base_dev"        # base_dev, base_test, ...
"""),
        _md("## 3. Install dependencies"),
        _code("!pip install -q -U transformers accelerate peft"),
        _md("## 4. Upload the prompts file"),
        _code("""
from google.colab import files
uploaded = files.upload()
PROMPTS = next(iter(uploaded))
print("prompts:", PROMPTS)
"""),
        _md("## 5. Generation code (copied verbatim from `eval/run_hf.py`)"),
        _code("%%writefile run_hf.py\n" + SOURCE.read_text()),
        _md("## 6. Generate"),
        _code("""
cmd = f"python run_hf.py --prompts {PROMPTS} --out {RUN} --model {MODEL}"
if ADAPTER:
    cmd += f" --adapter {ADAPTER}"
!{cmd}
"""),
        _md("## 7. Download the results"),
        _code("""
files.download(f"{RUN}.jsonl")
files.download(f"{RUN}.meta.json")
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def build_kaggle() -> dict:
    cells = [
        _md("""
# Phase 5: answer the test prompts with each fine-tuned run (Kaggle)

Greedy decoding with the same runner as Phase 2. Scoring happens locally, not here.

1. Add the private dataset holding `phase5_upload.zip` from `python -m eval.stage_kaggle`
   (**Add Input → Your Work → Datasets**). Kaggle may unzip it; either form works.
2. **Settings → Accelerator → GPU T4 x2** (one is used) and **Internet → on**.
3. **Save Version → Save & Run All (Commit)**. The tab can be closed.
4. From the version's **Output**, download `phase5_test_predictions.zip` and put it in `results/predictions/`.
"""),
        _md("## 1. Check the GPU"),
        _code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        _md("## 2. Settings\n\n`base` re-runs the untuned model on this hardware, for latency and cost on the "
            "same GPU as the fine-tuned runs. Library versions match the training runs."),
        _code('RUNS = ["ftA", "ftB", "ftC", "base"]\nMODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"'),
        _md("## 3. Install dependencies"),
        _code("!pip install -q -U accelerate transformers==5.24.0 peft==0.22.0"),
        _md("## 4. Find the inputs"),
        _code("""
import glob, json, os, zipfile

def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    return os.path.dirname(hits[0]) if hits else None

ROOT = find("adapters.json")
if ROOT is None:  # dataset kept the zip as is
    zips = sorted(glob.glob("/kaggle/input/**/phase5_upload.zip", recursive=True))
    assert zips, "phase5_upload.zip not found under /kaggle/input: add the dataset (Add Input)"
    zipfile.ZipFile(zips[0]).extractall("/tmp/phase5")
    ROOT = "/tmp/phase5"
PROMPTS = f"{ROOT}/prompts_test.jsonl"
ADAPTERS = json.load(open(f"{ROOT}/adapters.json"))
print(PROMPTS, ADAPTERS)
"""),
        _md("## 5. Generation code (copied verbatim from `eval/run_hf.py`)"),
        _code("%%writefile run_hf.py\n" + SOURCE.read_text()),
        _md("## 6. Generate, then zip the predictions"),
        _code("""
OUT = "phase5_test_predictions"
os.makedirs(OUT, exist_ok=True)
for run in RUNS:
    name = f"{run}_test" if run != "base" else "base_test_kaggle"
    flag = f"--adapter {ROOT}/adapters/{run}" if run != "base" else ""
    !python run_hf.py --prompts {PROMPTS} --out {OUT}/{name} --model {MODEL} {flag}
    meta_path = f"{OUT}/{name}.meta.json"
    assert os.path.exists(meta_path), f"{run} failed: see the log above"
    meta = json.load(open(meta_path))
    meta["adapter"] = ADAPTERS.get(run)  # repo path of the adapter, not the Kaggle mount
    json.dump(meta, open(meta_path, "w"), indent=2, sort_keys=True)

import shutil
shutil.make_archive(OUT, "zip", ".", OUT)
print(sorted(os.listdir(OUT)))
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
