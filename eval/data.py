"""Access to the dev and test sets.

Every load of the sealed test set verifies its checksum and appends a line to
results/test_runs.log (time, purpose, git commit, checksum), so the history of
test-set use is auditable. The plan allows test scoring only at the Phase 2
baseline and the Phase 5 final evaluation.
"""

from __future__ import annotations

import datetime as dt
import subprocess
from pathlib import Path

from verifier.split import DEV_PATH, TEST_PATH, load_jsonl, verify_test_checksum

ROOT = Path(__file__).resolve().parents[1]
TEST_LOG = ROOT / "results" / "test_runs.log"
SPLITS = ("dev", "test")


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        return out.stdout.strip() + ("-dirty" if dirty.strip() else "")
    except OSError:
        return "unknown"


def load_split(split: str, purpose: str | None = None, log_path: Path = TEST_LOG) -> list[dict]:
    """Records of a split. Loading `test` requires a purpose and is logged."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "dev":
        return load_jsonl(DEV_PATH)
    if not purpose:
        raise ValueError("loading the test set requires a purpose, which is logged")
    checksum = verify_test_checksum()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with log_path.open("a") as f:
        f.write(f"{stamp}\t{purpose}\t{git_commit()}\t{checksum[:16]}\n")
    return load_jsonl(TEST_PATH)
