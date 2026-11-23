"""Statistics checked against values computed by hand."""

import math

import numpy as np
import pytest

from eval.stats import latency_summary, mcnemar, paired_bootstrap, wilson


def test_wilson_matches_hand_computation():
    # p=0.7, n=200: center 0.69623, half-width 0.06302 (see PLAN.md: about ±6.5pp).
    w = wilson(140, 200)
    assert w.p == 0.7
    assert w.lo == pytest.approx(0.63321, abs=1e-4)
    assert w.hi == pytest.approx(0.75925, abs=1e-4)


def test_wilson_boundaries():
    # k=0: upper bound is z^2 / (n + z^2); k=n mirrors it.
    z2 = 1.959963984540054**2
    zero = wilson(0, 10)
    assert zero.lo == 0 and zero.hi == pytest.approx(z2 / (10 + z2))
    full = wilson(10, 10)
    assert full.hi == 1 and full.lo == pytest.approx(10 / (10 + z2))


def test_wilson_degenerate_and_invalid():
    assert math.isnan(wilson(0, 0).p)
    with pytest.raises(ValueError):
        wilson(5, 3)


def test_wilson_format():
    assert wilson(140, 200).fmt() == "70.0% [63.3, 75.9]"


def test_mcnemar_exact():
    # 10 discordant pairs favour b, 2 favour a: p = 2 * (C(12,0)+C(12,1)+C(12,2)) / 2^12.
    a = [True] * 2 + [False] * 10 + [True] * 50
    b = [False] * 2 + [True] * 10 + [True] * 50
    m = mcnemar(a, b)
    assert (m.only_a, m.only_b) == (2, 10)
    assert m.p_value == pytest.approx(2 * (1 + 12 + 66) / 4096)


def test_mcnemar_symmetric_and_no_discordance():
    a, b = [True, False, True, False], [False, True, True, False]
    assert mcnemar(a, b).p_value == mcnemar(b, a).p_value == 1.0
    assert mcnemar([True] * 5, [True] * 5).p_value == 1.0


def test_bootstrap_identical_models():
    a = [True, False] * 50
    r = paired_bootstrap(a, a)
    assert (r.diff, r.lo, r.hi, r.p_value) == (0.0, 0.0, 0.0, 1.0)


def test_bootstrap_clear_difference():
    rng = np.random.default_rng(0)
    a = list(rng.random(200) < 0.5)
    b = [True] * 200
    r = paired_bootstrap(a, b)
    assert r.diff == pytest.approx(1 - np.mean(a))
    assert r.lo > 0.3 and r.p_value < 0.001


def test_bootstrap_ci_close_to_normal_approximation():
    """For paired differences, the bootstrap SE should match sd(x)/sqrt(n)."""
    rng = np.random.default_rng(1)
    a = list(rng.random(200) < 0.6)
    b = list(rng.random(200) < 0.7)
    r = paired_bootstrap(a, b)
    x = np.asarray(b, float) - np.asarray(a, float)
    se = x.std(ddof=0) / math.sqrt(len(x))
    assert (r.hi - r.lo) / 2 == pytest.approx(1.96 * se, rel=0.1)


def test_bootstrap_deterministic():
    a, b = [True, False, False, True] * 25, [True, True, False, False] * 25
    assert paired_bootstrap(a, b) == paired_bootstrap(a, b)


def test_paired_inputs_required():
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])
    with pytest.raises(ValueError):
        paired_bootstrap([True], [True, False])


def test_latency_summary():
    s = latency_summary([0.1 * i for i in range(1, 11)])
    assert s.p50 == pytest.approx(0.55) and s.p90 == pytest.approx(0.91)
    assert math.isnan(latency_summary([]).p50)
