"""Every hand-written question must load, and every gold query must pass its checks."""

import pytest
import yaml

from verifier.items import TAGS, check_all, load_pool
from verifier.skeleton import Parser
from verifier.tests.conftest import needs_prometheus

ITEMS = load_pool()


def _write(tmp_path, items):
    (tmp_path / "checkout_api.yaml").write_text(yaml.safe_dump({"schema": "checkout_api", "items": items}))


def test_pool_loads():
    assert len(ITEMS) >= 90
    assert all(set(i.tags) <= set(TAGS) for i in ITEMS)


@pytest.mark.parametrize(
    "items, message",
    [
        ([{"id": "a", "question": "q1", "gold": "up", "tags": ["selector"]},
          {"id": "a", "question": "q2", "gold": "up", "tags": ["selector"]}], "duplicate id"),
        ([{"id": "a", "question": "Same?", "gold": "up", "tags": ["selector"]},
          {"id": "b", "question": "same?", "gold": "up", "tags": ["selector"]}], "duplicate question"),
        ([{"id": "a", "question": "q", "gold": "up", "tags": ["nope"]}], "unknown or missing tags"),
        ([{"id": "a", "question": "q", "gold": "up", "tags": []}], "unknown or missing tags"),
    ],
)
def test_invalid_items_rejected(tmp_path, items, message):
    _write(tmp_path, items)
    with pytest.raises(ValueError, match=message):
        load_pool(tmp_path)


@needs_prometheus
def test_every_gold_query_passes(pool, tmp_path):
    with Parser(tmp_path / "parser") as parser:
        reports = check_all(ITEMS, pool, parser)
    failures = {r.item.id: r.errors for r in reports if r.errors}
    assert failures == {}


@needs_prometheus
def test_checker_rejects_bad_gold(pool, tmp_path):
    from verifier.items import Item

    bad = [
        Item("x1", "checkout_api", "q", "sum(rate(http_requests_total[5m])", ("rate",)),  # parse error
        Item("x2", "checkout_api", "q", "sum(rate(http_request_total[5m]))", ("rate",)),  # unknown metric
        Item("x3", "checkout_api", "q", 'sum by (pod) (active_connections)', ("agg_by",)),  # unknown label
        Item("x4", "checkout_api", "q", "vector(0)", ("absent_or",)),  # all zero
        Item("x5", "checkout_api", "q", 'active_connections{instance="nope"}', ("selector",)),  # always empty
    ]
    with Parser(tmp_path / "parser") as parser:
        reports = check_all(bad, pool, parser)
    assert all(r.errors for r in reports), [(r.item.id, r.errors) for r in reports]


@needs_prometheus
def test_topk_tie_detected(pool):
    """Integer run counts tie at 4h22; topk(2) over them is ambiguous."""
    from verifier.compare import Verifier
    from verifier.items import topk_ties
    from verifier.skeleton import Parser

    v = Verifier(pool)
    with Parser() as parser:
        tied = topk_ties(parser.parse("topk(2, sum by (job_name) (increase(batch_job_runs_total[1h])))"),
                         "batch_scheduler", v)
        clear = topk_ties(parser.parse("topk(2, sum by (job_name) (increase(batch_job_duration_seconds_sum[1h])))"),
                          "batch_scheduler", v)
    assert tied and not clear
