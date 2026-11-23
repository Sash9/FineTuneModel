"""Validates data/schemas/ against the Phase 1.1 requirements."""

from collections import Counter

import pytest

from verifier.schema import SchemaError, load_all, load_schema

SCHEMAS = load_all()
ALL_METRICS = [m for s in SCHEMAS.values() for m in s.metrics]


def test_schema_count():
    assert 8 <= len(SCHEMAS) <= 12


def test_type_coverage():
    types = Counter(m.type for m in ALL_METRICS)
    assert types["counter"] >= 3
    assert types["gauge"] >= 4
    assert types["histogram"] >= 2
    # Metrics that must not get rate() or histogram_quantile().
    assert types["summary"] + types["info"] >= 1


def test_has_non_http_histogram():
    assert any(m.type == "histogram" and not m.name.startswith("http_") for m in ALL_METRICS)


@pytest.mark.parametrize(
    "name",
    [
        "http_requests_total",
        "jobs_processed_total",
        "errors_total",
        "process_resident_memory_bytes",
        "queue_depth",
        "node_cpu_utilization",
        "active_connections",
        "http_request_duration_seconds",
    ],
)
def test_metrics_named_in_plan_exist(name):
    assert any(m.name == name for m in ALL_METRICS)


def test_series_and_label_names():
    s = SCHEMAS["checkout_api"]
    assert "http_request_duration_seconds_bucket" in s.series_names()
    assert "http_request_duration_seconds" not in s.series_names()
    assert {"le", "route", "status"} <= s.label_names()
    assert "quantile" in SCHEMAS["auth_svc"].label_names()


def test_render_mentions_every_metric_and_label_value():
    for schema in SCHEMAS.values():
        text = schema.render()
        for m in schema.metrics:
            assert m.name in text
            for values in m.labels.values():
                for v in values:
                    assert v in text


def test_render_histogram_lists_inf_bucket():
    text = SCHEMAS["checkout_api"].render()
    assert "http_request_duration_seconds_bucket (label le: 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, +Inf)" in text


@pytest.mark.parametrize(
    "metric, message",
    [
        ({"name": "requests", "type": "counter", "help": "x"}, "_total"),
        ({"name": "x_bytes", "type": "gauge", "help": "x", "unit": "seconds"}, "unit"),
        ({"name": "x_seconds", "type": "histogram", "help": "x", "buckets": [1, 0.5, 2]}, "increasing"),
        ({"name": "x_seconds", "type": "summary", "help": "x", "quantiles": [1.5]}, "quantiles"),
        ({"name": "x", "type": "gauge", "help": "x", "labels": {"le": ["1"]}}, "reserved"),
        ({"name": "x", "type": "gauge", "help": "x", "labels": {"a": ["1", "1"]}}, "duplicate"),
        ({"name": "build", "type": "info", "help": "x"}, "_info"),
    ],
)
def test_invalid_metrics_rejected(tmp_path, metric, message):
    path = tmp_path / "bad.yaml"
    import yaml

    path.write_text(yaml.safe_dump({"name": "bad", "description": "d", "metrics": [metric]}))
    with pytest.raises(SchemaError, match=message):
        load_schema(path)
