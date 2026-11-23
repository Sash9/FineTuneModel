"""promtool must agree with the HTTP verifier, and must catch a wrong expectation."""

import pytest

from verifier.compare import Verifier
from verifier.promtool_check import build_test_file, cross_check
from verifier.schema import load_all
from verifier.tests.conftest import needs_prometheus
from verifier.tests.test_compare_pairs import EQUIVALENT

pytestmark = needs_prometheus

SCHEMA = load_all()["checkout_api"]

GOLDS = sorted({q for pair in EQUIVALENT for q in pair}) + [
    # NaN results (0/0) and infinities (x/0) need special handling in promtool.
    "(active_connections - active_connections) / (active_connections - active_connections)",
    "active_connections / (active_connections - active_connections)",
    "scalar(sum(active_connections) - sum(active_connections)) / 0",
    # Labels with special characters and an empty result.
    'sum by (route) (rate(http_requests_total{route="/cart"}[5m]))',
    'http_requests_total{route="/does-not-exist"}',
    "time() - 1767571200",
]


@pytest.fixture(scope="module")
def verifier(pool):
    return Verifier(pool)


def test_promtool_agrees_with_http(verifier):
    assert cross_check(SCHEMA, GOLDS, verifier) == {}


def test_promtool_detects_disagreement(verifier, monkeypatch):
    """Corrupt one expected value; promtool must report exactly that query."""
    import verifier.promtool_check as pc

    target = "avg(active_connections)"
    real = pc._exp_samples

    def corrupted(result):
        samples = real(result)
        if samples and result.result_type == "vector" and len(result.result) == 1 \
                and not result.result[0]["metric"]:
            samples[0]["value"] += 1
        return samples

    monkeypatch.setattr(pc, "_exp_samples", corrupted)
    failures = cross_check(SCHEMA, [target, 'active_connections{instance="checkout-1:8080"}'], verifier)
    assert list(failures) == [target]
    assert len(failures[target]) == 5  # one failure per evaluation time


def test_nan_queries_rewritten(verifier):
    text, _ = build_test_file(SCHEMA, [GOLDS[-6]], verifier)
    assert "!= bool" in text and ".nan" not in text.lower()
