"""Build the training sets for runs A, B and C in chat format.

    python -m train.make_sets

- A: 1,000 filtered examples (the first 1,000 of B's seeded order, so A is a subset of B)
- B: every filtered example
- C: unfiltered examples (parse + decontamination only), sampled to B's size

Each line is {"id", "messages": [system, user, assistant]}. System and user are
exactly the eval prompt (eval.prompt.build_messages); the assistant turn is the
query on one line, which the frozen parser reads back unchanged.
The .jsonl files are regenerated deterministically and gitignored;
train/data/manifest.json (committed) records their SHA256 and sizes.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from eval.prompt import build_messages, prompt_hash
from verifier.datagen import DEFAULT_SEED
from verifier.schema import load_all
from verifier.split import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
POOLS = ROOT / "data" / "train"
OUT = Path(__file__).resolve().parent / "data"
SIZE_A = 1000


def to_chat(row: dict, schemas) -> dict:
    messages = build_messages(schemas[row["schema"]], row["question"])
    return {"id": row["id"], "messages": messages + [{"role": "assistant", "content": row["query"]}]}


def build_sets(seed: int = DEFAULT_SEED) -> dict[str, list[dict]]:
    filtered = load_jsonl(POOLS / "filtered.jsonl")
    unfiltered = load_jsonl(POOLS / "unfiltered.jsonl")
    rng = random.Random(seed)
    b = filtered[:]
    rng.shuffle(b)
    c = rng.sample(unfiltered, len(b))
    return {"A": b[:SIZE_A], "B": b, "C": c}


def write_sets(seed: int = DEFAULT_SEED) -> dict:
    schemas = load_all()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "prompt_hash": prompt_hash(), "sets": {}}
    for name, rows in build_sets(seed).items():
        text = "".join(json.dumps(to_chat(r, schemas), sort_keys=True) + "\n" for r in rows)
        (OUT / f"train_{name}.jsonl").write_text(text)
        manifest["sets"][name] = {"n": len(rows), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                                  "patterns": len({r["pattern"] for r in rows})}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    print(json.dumps(write_sets(), indent=2))
