"""Write the frozen prompts for a split to a file the Colab notebook can read.

    python -m eval.export_prompts --split dev
    python -m eval.export_prompts --split test --purpose "phase 2 baseline: base model prompts"

Line 1 is a header {split, prompt_hash, n}; each later line is {id, messages}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.data import load_split
from eval.prompt import build_messages, prompt_hash
from verifier.schema import load_all

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "colab"


def export(split: str, purpose: str | None = None, out_dir: Path = OUT_DIR) -> Path:
    records, schemas = load_split(split, purpose), load_all()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"prompts_{split}.jsonl"
    lines = [json.dumps({"split": split, "prompt_hash": prompt_hash(), "n": len(records)})]
    lines += [json.dumps({"id": r["id"], "messages": build_messages(schemas[r["schema"]], r["question"])})
              for r in records]
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--purpose")
    a = ap.parse_args()
    print(f"wrote {export(a.split, a.purpose)}")


if __name__ == "__main__":
    main()
