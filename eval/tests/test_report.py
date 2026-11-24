"""The committed baseline table must match the scored prediction files it came from."""

import json

import pytest

from eval.predictions import PRED_DIR
from eval.report import RESULTS, build, render

pytestmark = pytest.mark.skipif(not (RESULTS / "baseline.json").exists(), reason="baseline not built yet")


def _accuracy(run):
    rows = [json.loads(l) for l in (PRED_DIR / f"{run}.scored.jsonl").read_text().splitlines() if l.strip()]
    return sum(r["outcome"] == "correct" for r in rows), len(rows)


def test_baseline_matches_scored_files():
    data = json.loads((RESULTS / "baseline.json").read_text())
    for label, prefix in [("Base small (Qwen2.5-Coder-1.5B-Instruct)", "base"), ("Teacher (Claude Sonnet 5.5)", "teacher")]:
        for split in ("dev", "test"):
            acc = data["models"][label][split]["accuracy"]
            assert (acc["k"], acc["n"]) == _accuracy(f"{prefix}_{split}")


def test_committed_table_is_current():
    """Regenerating gives the committed files exactly (no hand edits)."""
    data = build("baseline")
    assert json.loads(json.dumps(data, sort_keys=True)) == json.loads((RESULTS / "baseline.json").read_text())
    assert render("baseline", data) == (RESULTS / "baseline_table.md").read_text()


def test_all_baseline_runs_used_frozen_prompt():
    from eval.prompt import frozen_hash

    data = json.loads((RESULTS / "baseline.json").read_text())
    hashes = {m["prompt_hash"] for splits in data["models"].values() for m in splits.values()}
    assert hashes == {frozen_hash()}
