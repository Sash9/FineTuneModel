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
