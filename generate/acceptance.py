"""Phase 3 acceptance check. Prints a checklist and exits non-zero on failure.

1. Zero test skeleton hashes in the training data (both pools).
2. No held-out schema in the training data.
3. The funnel table exists.
4. The manual spot-check of 50 random kept examples is recorded and found fewer than 5 bad.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from verifier.datagen import DEFAULT_SEED
from verifier.split import HELDOUT_SCHEMAS, TEST_PATH, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train"
FUNNEL = ROOT / "results" / "data_funnel.md"


def run() -> list[tuple[str, bool, str]]:
    test_sk = {r["skeleton_hash"] for r in load_jsonl(TEST_PATH)}
    pools = {p: load_jsonl(TRAIN / f"{p}.jsonl") for p in ("filtered", "unfiltered")}
    checks = []
    leaked = {p: sum(r["skeleton_hash"] in test_sk for r in rows) for p, rows in pools.items()}
    checks.append(("Zero test skeletons in training data", not any(leaked.values()),
                   ", ".join(f"{p}: {n} of {len(pools[p])}" for p, n in leaked.items())))
    held = {p: sum(r["schema"] in HELDOUT_SCHEMAS for r in rows) for p, rows in pools.items()}
    checks.append(("No held-out schema in training data", not any(held.values()), str(held)))
    text = FUNNEL.read_text() if FUNNEL.exists() else ""
    checks.append(("Funnel table exists", "| Step |" in text, str(FUNNEL.relative_to(ROOT))))

    ids = json.loads((TRAIN / "spotcheck_ids.json").read_text())
    expected = [r["id"] for r in random.Random(DEFAULT_SEED).sample(pools["filtered"], 50)]
    m = re.search(r"Result: (\d+) of 50 questionable, (\d+) wrong", text)
    bad = int(m.group(1)) + int(m.group(2)) if m else None
    checks.append(("Spot-check of 50 seeded kept examples recorded, fewer than 5 bad",
                   ids == expected and bad is not None and bad < 5,
                   f"{bad} bad" if bad is not None else "not recorded"))
    return checks


def main() -> None:
    checks = run()
    for name, ok, detail in checks:
        print(f"[{'pass' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in checks) else 1)


if __name__ == "__main__":
    main()
