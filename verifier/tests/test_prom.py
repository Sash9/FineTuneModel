"""Integration tests: generated data served by a real Prometheus and queried over HTTP."""

import numpy as np
import pytest

from verifier import datagen
from verifier.datagen import STEP, WINDOW_START, parse_duration
from verifier.prom import PROM_DIR, PromPool, PromQLError, build_tsdb
from verifier.schema import load_all

pytestmark = pytest.mark.skipif(
    not (PROM_DIR / "prometheus").exists(), reason="prometheus not installed (make prometheus)"
)

SCHEMAS = ["checkout_api", "orders_consumer"]


def at(offset: str) -> int:
    return WINDOW_START + parse_duration(offset)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    """Generate the schemas under test into a temp dir, independent of `make data`."""
    gen = tmp_path_factory.mktemp("generated")
    datagen.write_all(gen, names=SCHEMAS)
    return gen, tmp_path_factory.mktemp("tsdb")


@pytest.fixture(scope="module")
def pool(dirs):
    gen, tsdb = dirs
    with PromPool(gen, tsdb) as p:
        yield p


def test_series_count(pool):
    r = pool.query("checkout_api", "count(http_requests_total)", at("3h"))
    assert r.result_type == "vector"
    assert r.result[0]["value"][1] == "72"  # 3 instances x 2 methods x 3 routes x 4 statuses


def test_raw_sample_matches_generator(pool):
    data = datagen.generate(load_all()["checkout_api"])
    series = next(s for s in data["active_connections"] if s.labels["instance"] == "checkout-1:8080")
    step = 1000
    r = pool.query("checkout_api", 'active_connections{instance="checkout-1:8080"}', WINDOW_START + step * STEP)
    assert float(r.result[0]["value"][1]) == series.values[step]


def test_rate_survives_counter_reset(pool):
    expr = 'sum(rate(http_requests_total{instance="checkout-2:8080"}[10m]))'
    r = pool.query("checkout_api", expr, at("2h40m"))  # window spans the 2h37m restart
    assert float(r.result[0]["value"][1]) > 0


def test_range_query(pool):
    r = pool.query_range("checkout_api", "sum(active_connections)", at("1h"), at("2h"), 60)
    assert r.result_type == "matrix"
    assert len(r.result[0]["values"]) == 61


def test_scalar_result(pool):
    r = pool.query("checkout_api", "scalar(sum(active_connections))", at("1h"))
    assert r.result_type == "scalar"


def test_late_series_absent_before_it_appears(pool):
    expr = 'active_connections{instance="checkout-3:8080"}'
    assert pool.query("checkout_api", expr, at("1h")).result == []
    assert len(pool.query("checkout_api", expr, at("2h")).result) == 1


def test_stale_series_detected_by_absent(pool):
    expr = 'absent(consumer_up{instance="consumer-3"})'
    assert pool.query("orders_consumer", expr, at("4h")).result == []
    # Default lookback is 5m, so the series is gone 5m after its last sample.
    assert pool.query("orders_consumer", expr, at("4h36m")).result[0]["value"][1] == "1"


def test_schemas_are_isolated(pool):
    r = pool.query("orders_consumer", "count(http_requests_total)", at("1h"))
    assert r.result == []


@pytest.mark.parametrize(
    "expr, kind",
    [
        ("sum(rate(http_requests_total[5m])", "parse"),
        ("rate(active_connections)", "parse"),
        ("http_requests_total{", "parse"),
        ("http_requests_total + on() http_requests_total", "exec"),
    ],
)
def test_errors_classified(pool, expr, kind):
    with pytest.raises(PromQLError) as err:
        pool.query("checkout_api", expr, at("1h"))
    assert err.value.kind == kind


def test_info_annotation_for_rate_on_gauge(pool):
    r = pool.query("checkout_api", "rate(active_connections[5m])", at("1h"))
    assert r.infos or r.warnings


def test_tsdb_reused_when_source_unchanged(dirs):
    gen, tsdb = dirs
    path = build_tsdb("checkout_api", gen, tsdb)
    blocks = sorted(p.name for p in path.iterdir() if p.is_dir())
    assert build_tsdb("checkout_api", gen, tsdb) == path
    assert sorted(p.name for p in path.iterdir() if p.is_dir()) == blocks
