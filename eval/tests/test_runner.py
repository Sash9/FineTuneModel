"""Test-set gate, scoring, and the Colab notebook."""

import json

import pytest

from eval import data
from eval.make_notebook import KAGGLE_NOTEBOOK, NOTEBOOK, SOURCE, build, build_kaggle
from eval.score import score_records, summarize
from verifier.compare import Verifier
from verifier.tests.conftest import needs_prometheus


def test_dev_loads_without_logging(tmp_path):
    log = tmp_path / "log"
    assert len(data.load_split("dev", log_path=log)) == 60
    assert not log.exists()


def test_test_requires_purpose_and_is_logged(tmp_path):
    log = tmp_path / "log"
    with pytest.raises(ValueError, match="purpose"):
        data.load_split("test", log_path=log)
    assert len(data.load_split("test", "unit test", log_path=log)) == 210
    line = log.read_text().splitlines()[-1].split("\t")
    assert line[1] == "unit test" and len(line) == 4


def test_unknown_split():
    with pytest.raises(ValueError):
        data.load_split("train")


@needs_prometheus
def test_score_records(pool):
    gold = data.load_split("dev")[:4]
    preds = [
        {"id": gold[0]["id"], "raw": f"```promql\n{gold[0]['gold']}\n```"},  # fenced gold: correct
        {"id": gold[1]["id"], "raw": "sum(rate(x[5m])"},  # unbalanced: parse error
        {"id": gold[2]["id"], "raw": ""},  # empty output
        {"id": gold[3]["id"], "raw": "", "error": "RateLimitError"},  # generation failed
    ]
    rows = score_records(gold, preds, Verifier(pool))
    assert [r["outcome"] for r in rows] == ["correct", "parse_error", "parse_error", "exec_error"]
    assert "accuracy      25.0%" in summarize(rows)


def test_score_requires_every_prediction():
    gold = data.load_split("dev")[:2]
    with pytest.raises(ValueError, match="no prediction"):
        score_records(gold, [{"id": gold[0]["id"], "raw": "up"}], verifier=None)


@pytest.mark.parametrize("kind", ["colab", "kaggle"])
def test_notebook_embeds_current_runner(kind):
    nb, path = (build(), NOTEBOOK) if kind == "colab" else (build_kaggle(), KAGGLE_NOTEBOOK)
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert any(c == ("%%writefile run_hf.py\n" + SOURCE.read_text()).strip("\n") for c in code)
    assert json.loads(path.read_text()) == json.loads(json.dumps(nb)), "rebuild: python -m eval.make_notebook"
