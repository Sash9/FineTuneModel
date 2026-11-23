"""Comparator logic on hand-built results (no Prometheus needed)."""

import math

import pytest

from verifier.compare import compare_results, rtol_for, values_match
from verifier.prom import QueryResult

T = 1767580000


def vec(*series) -> QueryResult:
    """vec(({"a": "1"}, "2.5"), ...)"""
    return QueryResult("vector", [{"metric": m, "value": [T, v]} for m, v in series], [], [])


def scalar(v: str) -> QueryResult:
    return QueryResult("scalar", [T, v], [], [])


def matrix(*series) -> QueryResult:
    return QueryResult("matrix", [{"metric": m, "values": vs} for m, vs in series], [], [])


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (1.0, 1.0 + 1e-9, True),
        (1.0, 1.001, False),
        (0.0, 1e-12, True),  # absolute tolerance near zero
        (math.nan, math.nan, True),
        (math.nan, 0.0, False),
        (math.inf, math.inf, True),
        (math.inf, -math.inf, False),
    ],
)
def test_values_match(a, b, expected):
    assert values_match(a, b) is expected


def test_identical_vectors_correct():
    r = vec(({"route": "/cart"}, "1.5"), ({"route": "/orders"}, "0.5"))
    assert compare_results(r, r).outcome == "correct"


def test_order_ignored_by_default():
    a = vec(({"route": "/cart"}, "1.5"), ({"route": "/orders"}, "0.5"))
    b = vec(({"route": "/orders"}, "0.5"), ({"route": "/cart"}, "1.5"))
    assert compare_results(a, b).outcome == "correct"
    assert compare_results(a, b, ordered=True).outcome == "wrong_values"


def test_ordered_allows_ties_in_any_order():
    a = vec(({"r": "a"}, "2"), ({"r": "b"}, "1"), ({"r": "c"}, "1"))
    b = vec(({"r": "a"}, "2"), ({"r": "c"}, "1"), ({"r": "b"}, "1"))
    assert compare_results(a, b, ordered=True).outcome == "correct"


def test_name_label_ignored():
    a = vec(({"__name__": "up", "instance": "x"}, "1"))
    b = vec(({"instance": "x"}, "1"))
    assert compare_results(a, b).outcome == "correct"


def test_name_kept_when_dropping_it_would_collide():
    a = vec(({"__name__": "a", "i": "x"}, "1"), ({"__name__": "b", "i": "x"}, "2"))
    b = vec(({"__name__": "a", "i": "x"}, "2"), ({"__name__": "b", "i": "x"}, "1"))
    assert compare_results(a, b).outcome == "wrong_values"


def test_scalar_vs_single_vector_normalized():
    v = compare_results(vec(({}, "3")), scalar("3"))
    assert v.outcome == "correct" and v.type_mismatch


def test_categories():
    gold = vec(({"route": "/cart"}, "1.5"))
    assert compare_results(gold, vec()).outcome == "empty_result"
    assert compare_results(gold, vec(({"method": "GET"}, "1.5"))).outcome == "wrong_labels"
    assert compare_results(gold, vec(({"route": "/cart"}, "1.6"))).outcome == "wrong_values"
    assert compare_results(vec(), gold).outcome == "wrong_labels"  # gold empty, candidate not


def test_both_empty_correct():
    assert compare_results(vec(), vec()).outcome == "correct"


def test_nan_matches_only_nan():
    assert compare_results(vec(({}, "NaN")), vec(({}, "NaN"))).outcome == "correct"
    assert compare_results(vec(({}, "NaN")), vec(({}, "0"))).outcome == "wrong_values"


def test_matrix_compared_point_by_point():
    a = matrix(({"r": "x"}, [[T, "1"], [T + 300, "2"]]))
    b = matrix(({"r": "x"}, [[T, "1"], [T + 300, "2.5"]]))
    c = matrix(({"r": "x"}, [[T, "1"]]))
    assert compare_results(a, a).outcome == "correct"
    assert compare_results(a, b).outcome == "wrong_values"
    assert compare_results(a, c).outcome == "wrong_values"


def test_quantile_tolerance_selected_from_gold():
    assert rtol_for("histogram_quantile(0.9, sum by (le) (rate(x_bucket[5m])))") == 1e-3
    assert rtol_for("sum(rate(x[5m]))") == 1e-6
