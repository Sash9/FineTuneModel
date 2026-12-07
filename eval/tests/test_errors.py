"""Error categories: the first heuristic that fires wins; overrides use known categories."""

import pytest
import yaml

from eval.errors import CATEGORIES, OVERRIDES, categorize
from verifier.skeleton import Parser
from verifier.tests.conftest import needs_prometheus


@pytest.fixture(scope="module")
def parser():
    with Parser() as p:
        yield p


@needs_prometheus
@pytest.mark.parametrize("gold, pred, outcome, want", [
    ("sum(rate(a[5m]))", "sum(rate(a[5m])", "parse_error", "syntax"),
    ("sum(rate(a[5m]))", "sum(rate(b[5m]))", "wrong_values", "wrong_metric"),
    ("sum(rate(a[5m]))", "sum(a)", "wrong_values", "wrong_function"),
    ("sum by (x) (rate(a[5m]))", "sum by (y) (rate(a[5m]))", "wrong_labels", "wrong_grouping"),
    ("a / on (x) b", "a / b", "empty_result", "wrong_grouping"),
    ("sum(rate(a[1h]))", "sum(rate(a[5m]))", "wrong_values", "wrong_window/offset"),
    ("a - a offset 1h", "a - a offset 30m", "wrong_values", "wrong_window/offset"),
    ("a > 0.8", "a > 0.7", "wrong_labels", "other"),
    ('a{x="1"}', 'a{x="2"}', "empty_result", "other"),
])
def test_categorize(parser, gold, pred, outcome, want):
    assert categorize(gold, pred, outcome, parser)[0] == want


@needs_prometheus
def test_all_firing_categories_listed(parser):
    _, fired = categorize("sum by (x) (rate(a[1h]))", "max by (y) (rate(b[5m]))", "wrong_values", parser)
    assert fired == ["wrong_metric", "wrong_function", "wrong_grouping", "wrong_window/offset"]


def test_overrides_use_known_categories():
    data = yaml.safe_load(OVERRIDES.read_text())
    assert data and all(v["category"] in CATEGORIES and v.get("note") for v in data.values())


def test_spend_log_parses(tmp_path):
    from eval.cost_latency import spend_by_run

    log = tmp_path / "spend.log"
    log.write_text("# header\n2026-11-24\tgen1\tbatch\t350 requests\t$1.50\n2026-11-25\tgen1\tbatch\t1 requests\t$0.25\n")
    assert spend_by_run(log) == {"gen1": 1.75}


def test_readme_matches_results():
    import json

    from eval.readme import README, RESULTS, SECTIONS, render

    data = {src: json.loads((RESULTS / f"{src}.json").read_text()) for src, _ in SECTIONS.values()}
    assert render(README.read_text(), data) == README.read_text(), \
        "rebuild: python -m eval.readme"
