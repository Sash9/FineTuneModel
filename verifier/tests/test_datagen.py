"""Checks that the generated sample data has the properties Phase 1.2 requires."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from verifier import datagen
from verifier.datagen import STEP, DataGenError, Series, generate, parse_duration, to_openmetrics
from verifier.schema import Schema, load_all

SCHEMAS = load_all()
PROMTOOL = Path(__file__).resolve().parents[2] / ".tools" / "prometheus" / "promtool"


@pytest.fixture(scope="module")
def data() -> dict[str, dict[str, list[Series]]]:
    return {name: generate(schema) for name, schema in SCHEMAS.items()}


def _find(series: list[Series], **labels) -> Series:
    matches = [s for s in series if all(s.labels.get(k) == v for k, v in labels.items())]
    assert len(matches) == 1, f"{len(matches)} series match {labels}"
    return matches[0]


def _step(text: str) -> int:
    return parse_duration(text) // STEP


def _cumulative(schema: Schema, data) -> list[tuple[str, Series]]:
    out = []
    for m in schema.metrics:
        for s in data[m.name]:
            if m.type in ("counter", "histogram") or s.name.endswith(("_sum", "_count")):
                out.append((m.name, s))
    return out


def test_deterministic():
    schema = SCHEMAS["checkout_api"]
    a = to_openmetrics(schema, generate(schema, seed=1))
    b = to_openmetrics(schema, generate(schema, seed=1))
    c = to_openmetrics(schema, generate(schema, seed=2))
    assert a == b
    assert a != c


def test_window_and_resolution(data):
    assert datagen.N_STEPS == 6 * 3600 // 15 + 1
    s = data["checkout_api"]["active_connections"][0]
    assert len(s.values) == datagen.N_STEPS


def test_values_finite_and_non_negative(data):
    for series_by_metric in data.values():
        for series in series_by_metric.values():
            for s in series:
                present = s.values[~np.isnan(s.values)]
                assert np.all(np.isfinite(present)) and np.all(present >= 0), s.name


def test_counters_only_drop_at_restarts(data):
    drops_seen = 0
    for name, schema in SCHEMAS.items():
        events = datagen.parse_events(schema)
        for metric, s in _cumulative(schema, data[name]):
            base = {k: v for k, v in s.labels.items() if k not in ("le", "quantile")}
            restarts = {e.at for e in events if e.kind == "restart" and e.applies(metric, base)}
            diffs = np.diff(s.values)
            drops = {i + 1 for i in np.flatnonzero(diffs < 0)}
            assert drops <= restarts, f"{name} {s.name}{s.labels} drops at {sorted(drops - restarts)}"
            drops_seen += len(drops)
    assert drops_seen > 0, "no counter reset anywhere"


def test_restart_resets_counter(data):
    s = _find(
        data["checkout_api"]["http_requests_total"],
        instance="checkout-2:8080", method="GET", route="/cart", status="200",
    )
    at = _step("2h37m")
    assert s.values[at] < s.values[at - 1] / 10


def test_histogram_buckets_cumulative(data):
    for name, schema in SCHEMAS.items():
        for m in schema.metrics:
            if m.type != "histogram":
                continue
            series = data[name][m.name]
            for labels in m.label_sets():
                buckets = [_find(series, **labels, le=le) for le in
                           [datagen.fmt_bound(b) for b in m.buckets] + ["+Inf"]]
                stacked = np.stack([b.values for b in buckets])
                present = ~np.isnan(stacked[0])
                assert np.all(np.diff(stacked[:, present], axis=0) >= 0), f"{m.name}{labels}"
                count = next(s for s in series if s.name == f"{m.name}_count" and s.labels == labels)
                np.testing.assert_array_equal(stacked[-1], count.values)


def test_summary_quantiles_ordered(data):
    for name, schema in SCHEMAS.items():
        for m in schema.metrics:
            if m.type != "summary":
                continue
            for labels in m.label_sets():
                qs = [_find(data[name][m.name], **labels, quantile=datagen.fmt_bound(q)) for q in m.quantiles]
                stacked = np.stack([q.values for q in qs])
                assert np.all(np.diff(stacked, axis=0) > 0)


def test_series_appears_partway(data):
    s = data["checkout_api"]["active_connections"]
    late = _find(s, instance="checkout-3:8080").values
    at = _step("1h30m")
    assert np.all(np.isnan(late[:at])) and not np.any(np.isnan(late[at:]))
    # A counter on a newly appeared instance starts near zero.
    c = _find(data["checkout_api"]["http_requests_total"],
              instance="checkout-3:8080", method="GET", route="/cart", status="200")
    assert c.values[at] == 0


def test_series_goes_stale(data):
    s = _find(data["orders_consumer"]["consumer_up"], instance="consumer-3").values
    at = _step("4h30m")
    assert not np.any(np.isnan(s[:at])) and np.all(np.isnan(s[at:]))


def test_uneven_traffic(data):
    """Per-label-value rates must differ, so topk and by(...) answers are distinguishable."""
    series = data["checkout_api"]["http_requests_total"]
    for label in ("instance", "route", "status"):
        totals = {}
        for s in series:
            if not np.isnan(s.values[0]):
                totals[s.labels[label]] = totals.get(s.labels[label], 0) + s.values[-1] - s.values[0]
        values = sorted(totals.values())
        assert all(b > a * 1.1 for a, b in zip(values, values[1:])), f"{label}: {totals}"


def test_incident_raises_error_rate(data):
    s = _find(data["checkout_api"]["http_requests_total"],
              instance="checkout-1:8080", method="GET", route="/cart", status="500")
    rate = np.diff(s.values)
    start, end = _step("4h"), _step("4h40m")
    assert rate[start:end].mean() > 4 * rate[: start - 1].mean()


def test_values_change_over_time(data):
    """Non-constant gauges must vary, so the K=5 evaluation timestamps disagree."""
    steps = np.linspace(0, datagen.N_STEPS - 1, 7).astype(int)[1:-1]  # 5 interior points
    for name, schema in SCHEMAS.items():
        for m in schema.metrics:
            if m.type != "gauge" or m.sample.get("kind", "walk") not in ("walk", "ratio"):
                continue
            for s in data[name][m.name]:
                sampled = s.values[steps]
                sampled = sampled[~np.isnan(sampled)]
                assert len(np.unique(sampled)) >= 3, f"{name} {m.name}{s.labels}: {sampled}"


@pytest.mark.parametrize(
    "schema, part, whole, match",
    [
        ("node_exporter", "node_memory_MemAvailable_bytes", "node_memory_MemTotal_bytes", ("instance",)),
        ("node_exporter", "node_filesystem_avail_bytes", "node_filesystem_size_bytes", ("instance", "mountpoint")),
    ],
)
def test_part_below_whole(data, schema, part, whole, match):
    for p in data[schema][part]:
        w = _find(data[schema][whole], **{k: p.labels[k] for k in match})
        assert np.all(p.values < w.values), p.labels


def test_working_set_below_memory_limit(data):
    k8s = data["k8s_cluster"]
    for s in k8s["container_memory_working_set_bytes"]:
        limit = _find(k8s["kube_pod_container_resource_limits"], **s.labels, resource="memory")
        assert np.all(s.values < limit.values), s.labels


def test_bad_event_rejected():
    schema = SCHEMAS["checkout_api"]
    bad = Schema(schema.name, schema.description, schema.metrics,
                 ({"kind": "restart", "match": {"instance": "nope"}, "at": "1h"},))
    with pytest.raises(DataGenError, match="matches no series"):
        datagen.parse_events(bad)


def test_bad_duration_rejected():
    with pytest.raises(DataGenError):
        parse_duration("2 hours")


@pytest.mark.skipif(not PROMTOOL.exists(), reason="promtool not installed (make prometheus)")
def test_promtool_backfills_output(tmp_path):
    schema = SCHEMAS["postgres_db"]
    data = generate(schema)
    path = tmp_path / "postgres_db.om"
    path.write_text(to_openmetrics(schema, data))
    subprocess.run(
        [str(PROMTOOL), "tsdb", "create-blocks-from", "openmetrics", str(path), str(tmp_path / "tsdb")],
        check=True, capture_output=True,
    )
    listing = subprocess.run(
        [str(PROMTOOL), "tsdb", "list", str(tmp_path / "tsdb")], check=True, capture_output=True, text=True
    ).stdout
    total = sum(int(line.split()[-4]) for line in listing.splitlines()[1:])
    expected = sum(int(np.sum(~np.isnan(s.values))) for series in data.values() for s in series)
    assert total == expected
