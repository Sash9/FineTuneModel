"""Phase 5 staging: the dev-chosen adapter of each run goes into the upload."""

import json

import pytest

from eval.stage_kaggle import ADAPTER_FILES, RUNS, chosen_adapters


def _run(tmp, run, chosen, files=ADAPTER_FILES):
    d = tmp / f"run_{run}"
    (d / chosen).mkdir(parents=True)
    (d / "selection.json").write_text(json.dumps({"chosen": chosen}))
    for f in files:
        (d / chosen / f).write_text("x")


def test_chosen_adapters(tmp_path):
    for i, r in enumerate(RUNS):
        _run(tmp_path, r, f"step-{10 + i}")
    got = chosen_adapters(tmp_path)
    assert {k: v.name for k, v in got.items()} == {"ftA": "step-10", "ftB": "step-11", "ftC": "step-12"}


def test_missing_weights_fail(tmp_path):
    for r in RUNS:
        _run(tmp_path, r, "step-1", files=ADAPTER_FILES[:1])
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        chosen_adapters(tmp_path)
