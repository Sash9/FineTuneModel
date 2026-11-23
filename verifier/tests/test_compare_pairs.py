"""Known-equivalent and known-wrong query pairs, scored on real Prometheus.

Phase 1 acceptance: equivalent pairs must score correct, and wrong pairs must
score wrong in the expected category.
"""

import pytest

from verifier.compare import Verifier
from verifier.tests.conftest import needs_prometheus

pytestmark = needs_prometheus

RATE = "rate(http_requests_total[5m])"
P95 = "histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket[5m])))"

EQUIVALENT = [
    (f"sum by (route) ({RATE})", f"sum without (instance, method, status) ({RATE})"),
    (
        f'sum(rate(http_requests_total{{status=~"5.."}}[5m])) / sum({RATE})',
        f'sum(rate(http_requests_total{{status=~"500|503"}}[5m])) / sum({RATE})',
    ),
    ("increase(http_requests_total[1h])", "rate(http_requests_total[1h]) * 3600"),
    ("avg(active_connections)", "sum(active_connections) / count(active_connections)"),
    ("active_connections > 100", "100 < active_connections"),
    ("active_connections", "active_connections * 1"),  # drops __name__
    (f"sum({RATE})", f"scalar(sum({RATE}))"),  # scalar vs one-element vector
    (P95, "histogram_quantile(0.95, sum without (instance, method, route) (rate(http_request_duration_seconds_bucket[5m])))"),
    (f"topk(2, sum by (route) ({RATE}))", f"topk(2, sum by (route) ({RATE}))"),
    ("sum(rate(http_requests_total[5m] offset 1h))", "sum(rate(http_requests_total[5m] offset 60m))"),
]

WRONG = [
    # missing rate on a counter
    (f"sum({RATE})", "sum(http_requests_total)", "wrong_values"),
    # wrong `by` label
    (f"sum by (route) ({RATE})", f"sum by (method) ({RATE})", "wrong_labels"),
    # wrong quantile
    (P95, P95.replace("0.95", "0.99"), "wrong_values"),
    # dropped `le`, so histogram_quantile has nothing to work with
    (P95, "histogram_quantile(0.95, sum by (route) (rate(http_request_duration_seconds_bucket[5m])))", "empty_result"),
    # delta on a counter that resets
    ('sum(rate(http_requests_total{instance="checkout-2:8080"}[1h]))',
     'sum(delta(http_requests_total{instance="checkout-2:8080"}[1h])) / 3600', "wrong_values"),
    # wrong window
    (f"sum({RATE})", "sum(rate(http_requests_total[1h]))", "wrong_values"),
    # misspelled metric
    (f"sum({RATE})", "sum(rate(http_request_total[5m]))", "empty_result"),
    # extra filter
    (f"sum by (status) ({RATE})", 'sum by (status) (rate(http_requests_total{route="/cart"}[5m]))', "wrong_values"),
    # syntax error
    (f"sum({RATE})", "sum(rate(http_requests_total[5m])", "parse_error"),
    # many-to-many match
    ("active_connections", "http_requests_total + on() http_requests_total", "exec_error"),
    # averaging a histogram instead of using histogram_quantile
    (P95, "avg(rate(http_request_duration_seconds_sum[5m]) / rate(http_request_duration_seconds_count[5m]))",
     "wrong_values"),
]


@pytest.fixture(scope="module")
def verifier(pool):
    return Verifier(pool)


@pytest.mark.parametrize("gold, candidate", EQUIVALENT)
def test_equivalent_pairs_correct(verifier, gold, candidate):
    v = verifier.check("checkout_api", gold, candidate)
    assert v.outcome == "correct", v.detail


@pytest.mark.parametrize("gold, candidate, expected", WRONG)
def test_wrong_pairs_categorized(verifier, gold, candidate, expected):
    v = verifier.check("checkout_api", gold, candidate)
    assert v.outcome == expected, f"{v.outcome}: {v.detail}"


def test_ordered_question_requires_order(verifier):
    gold = f"sort_desc(sum by (route) ({RATE}))"
    assert verifier.check("checkout_api", gold, f"sort(sum by (route) ({RATE}))").outcome == "correct"
    v = verifier.check("checkout_api", gold, f"sort(sum by (route) ({RATE}))", ordered=True)
    assert v.outcome == "wrong_values"


def test_absent_matches_when_both_empty(verifier):
    gold = 'absent(consumer_up{instance="consumer-3"})'
    v = verifier.check("orders_consumer", gold, gold)
    assert v.correct
    # Gold is empty before consumer-3 goes stale and non-empty after.
    results = verifier.gold_results("orders_consumer", gold)
    assert [len(r.result) for r in results] == [0, 0, 0, 0, 1]
    # A candidate that is always empty fails at the time gold has a result.
    v = verifier.check("orders_consumer", gold, "absent(consumer_up)")
    assert v.outcome == "empty_result" and v.per_time == ["correct"] * 4 + ["empty_result"]


def test_range_query_check(verifier):
    gold = f"sum({RATE})"
    assert verifier.check("checkout_api", gold, gold, range_query=True).correct
    v = verifier.check("checkout_api", gold, "sum(rate(http_requests_total[10m]))", range_query=True)
    assert v.outcome == "wrong_values"


def test_gold_failure_raises(verifier):
    from verifier.prom import PromQLError

    with pytest.raises(PromQLError):
        verifier.check("checkout_api", "sum(", "sum(x)")
