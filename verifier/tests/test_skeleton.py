"""Skeletons abstract names, values, durations and numbers, and keep structure."""

import pytest

from verifier.prom import PromQLError
from verifier.skeleton import Parser, _duration
from verifier.tests.conftest import needs_prometheus
from verifier.tests.test_compare_pairs import EQUIVALENT, WRONG

pytestmark = needs_prometheus


@pytest.fixture(scope="module")
def parser(tmp_path_factory):
    with Parser(tmp_path_factory.mktemp("parser")) as p:
        yield p


@pytest.mark.parametrize(
    "expr, skeleton",
    [
        ("histogram_quantile(0.95, sum by (le, route) (rate(x_bucket[5m])))",
         "histogram_quantile(N, sum by (L, le) (rate(M[D])))"),
        ('sum(rate(http_requests_total{status=~"5.."}[5m])) / sum(rate(http_requests_total[5m]))',
         "sum (rate(M{L=~V}[D])) / sum (rate(M[D]))"),
        ("topk(3, sum by (route) (rate(x[5m])))", "topk (N, sum by (L) (rate(M[D])))"),
        ("a / on (instance) group_left (version) b_info", "M / on (L) group_left (L) M"),
        ("max_over_time(rate(x[5m])[1h:1m])", "max_over_time((rate(M[D]))[D:D])"),
        ("max_over_time(rate(x[5m])[1h:])", "max_over_time((rate(M[D]))[D:])"),
        ("rate(x[5m] offset 1w)", "rate(M[D] offset D)"),
        ("x @ 1767571200", "M @ N"),
        ("x @ end()", "M @ end()"),
        ('absent(up{job="a"}) or vector(0)', "absent(M{L=V}) or vector(N)"),
        ("x > bool 3", "M > bool N"),
        ("-x", "-(M)"),
        ('{__name__=~"a|b"}', "{__name__=~V}"),
        ('label_replace(x, "a", "$1", "b", "(.*)")', "label_replace(M, V, V, V, V)"),
        ("sum without (a, b) (x)", "sum without (L, L) (x)".replace("(x)", "(M)")),
        ('x{quantile="0.99"}', "M{quantile=V}"),
    ],
)
def test_skeleton(parser, expr, skeleton):
    assert parser.skeleton(expr) == skeleton


@pytest.mark.parametrize(
    "a, b",
    [
        # Different names, values, durations and numbers.
        ("sum by (route) (rate(http_requests_total[5m]))", "sum by (queue) (rate(messages_consumed_total[1h]))"),
        ('x{a="1", b=~"2"}', 'y{b=~"9", a="8"}'),  # matcher order
        ("histogram_quantile(0.9, x)", "histogram_quantile(0.99, y)"),
        # Formatting and redundant parentheses.
        ("sum(rate(x[5m]))", "  sum ( (rate( x [5m] )) )"),
        ("(a / b) * 100", "a / b * 100"),
    ],
)
def test_same_skeleton(parser, a, b):
    assert parser.skeleton_hash(a) == parser.skeleton_hash(b)


@pytest.mark.parametrize(
    "a, b",
    [
        ("histogram_quantile(0.95, sum by (le) (rate(x[5m])))",
         "histogram_quantile(0.95, sum by (le, route) (rate(x[5m])))"),
        ("sum(rate(x[5m]))", "sum(increase(x[5m]))"),
        ("sum(rate(x[5m]))", "avg(rate(x[5m]))"),
        ("sum by (a) (x)", "sum without (a) (x)"),
        ("sum by (a) (x)", "sum by (a, b) (x)"),
        ("rate(x[5m])", "rate(x[5m] offset 1h)"),
        ('x{a="1"}', 'x{a=~"1"}'),
        ('x{a="1"}', 'x{a="1", b="2"}'),
        ("a > 1", "a > bool 1"),
        ("a / b", "a / on (c) b"),
        ("a / b * 100", "a / (b * 100)"),
        ("rate(x[5m])", "irate(x[5m])"),
    ],
)
def test_different_skeleton(parser, a, b):
    assert parser.skeleton_hash(a) != parser.skeleton_hash(b)


def test_normalize(parser):
    assert parser.normalize('sum(rate(x{b="1",a="2"}[300s]))') == parser.normalize(
        'sum ( rate(x{a="2", b="1"}[5m]) )'
    )
    assert parser.normalize("rate(x[5m])") != parser.normalize("rate(x[10m])")
    assert parser.normalize("rate(x[90m] offset 1d)") == "rate(x[1h30m] offset 1d)"


def test_hash_format(parser):
    h = parser.skeleton_hash("sum(x)")
    assert len(h) == 16 and int(h, 16) >= 0


def test_all_test_queries_parse(parser):
    queries = {q for pair in EQUIVALENT for q in pair} | {g for g, _, _ in WRONG}
    queries |= {c for _, c, kind in WRONG if kind != "parse_error"}
    for q in queries:
        assert parser.skeleton(q)


def test_parse_error(parser):
    with pytest.raises(PromQLError) as err:
        parser.skeleton("sum(rate(x[5m])")
    assert err.value.kind == "parse"


@pytest.mark.parametrize("ms, text", [(300_000, "5m"), (5_400_000, "1h30m"), (604_800_000, "7d"), (-60_000, "-1m")])
def test_duration(ms, text):
    assert _duration(ms) == text
