"""Checkpoint selection on dev: best dev accuracy wins, ties go to the earlier step."""

import json

from eval.data import load_split
from train.select import select
from verifier.compare import Verifier
from verifier.tests.conftest import needs_prometheus


def _run_dir(tmp_path, step_answers: dict[int, str]):
    dev = load_split("dev")
    d = tmp_path / "run_X"
    for step, kind in step_answers.items():
        s = d / f"step-{step}"
        s.mkdir(parents=True)
        preds = [{"id": r["id"], "raw": r["gold"] if kind == "gold" else "", "error": None} for r in dev]
        (s / "dev_predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
    (d / "train_meta.json").write_text(json.dumps({"train_sha256": "x", "hardware": "Tesla T4", "wall_clock_s": 60}))
    return d


@needs_prometheus
def test_best_dev_checkpoint_chosen(pool, tmp_path):
    sel = select("X", _run_dir(tmp_path, {10: "empty", 20: "gold", 30: "empty"}), Verifier(pool))
    assert sel["chosen"] == "step-20"
    assert [s["dev_correct"] for s in sel["steps"]] == [0, 60, 0]


@needs_prometheus
def test_ties_go_to_earlier_step(pool, tmp_path):
    sel = select("X", _run_dir(tmp_path, {10: "gold", 20: "gold"}), Verifier(pool))
    assert sel["chosen"] == "step-10"
