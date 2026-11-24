"""Build notebooks/run_small_model.ipynb from eval/run_hf.py.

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


def main() -> None:
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
