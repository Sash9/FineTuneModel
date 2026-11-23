"""Statistics for comparing models on the same questions.

- `wilson`: 95% Wilson score interval for a proportion (accuracy, syntax-valid rate).
- `mcnemar`: exact McNemar test on paired correct/incorrect outcomes.
- `paired_bootstrap`: CI and p-value for a difference in accuracy, resampling
  questions (both models keep their answers to each resampled question).
- `latency_summary`: p50/p90 of per-query latencies.

Every model answers the same questions, so model-vs-model comparisons use the
paired tests, never two independent intervals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Z95 = 1.959963984540054  # two-sided 95% normal quantile
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261121


@dataclass(frozen=True)
class Proportion:
    k: int
    n: int
    p: float
    lo: float
    hi: float

    def fmt(self) -> str:
        """'70.0% [63.3, 75.9]'"""
        return f"{100 * self.p:.1f}% [{100 * self.lo:.1f}, {100 * self.hi:.1f}]"


def wilson(k: int, n: int, z: float = Z95) -> Proportion:
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return Proportion(0, 0, math.nan, math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At k=0 and k=n the exact bounds are 0 and 1; set them rather than trust float rounding.
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return Proportion(k, n, p, lo, hi)


@dataclass(frozen=True)
class McNemar:
    only_a: int  # a correct, b wrong
    only_b: int  # b correct, a wrong
    p_value: float


def mcnemar(a: list[bool], b: list[bool]) -> McNemar:
    """Exact (binomial) two-sided McNemar test on paired outcomes."""
    if len(a) != len(b):
        raise ValueError("outcome lists must be paired")
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return McNemar(0, 0, 1.0)
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return McNemar(only_a, only_b, min(1.0, 2 * tail))


@dataclass(frozen=True)
class BootstrapDiff:
    diff: float  # accuracy(b) - accuracy(a)
    lo: float
    hi: float
    p_value: float
    resamples: int


def paired_bootstrap(a: list[bool], b: list[bool], resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: int = BOOTSTRAP_SEED) -> BootstrapDiff:
    """Percentile 95% CI and two-sided p-value for accuracy(b) - accuracy(a)."""
    if len(a) != len(b) or not a:
        raise ValueError("outcome lists must be paired and non-empty")
    x = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(resamples, len(x)))
    diffs = x[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value from the bootstrap distribution's mass on either side of 0.
    p = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    if np.all(x == 0):
        p = 1.0
    return BootstrapDiff(float(x.mean()), float(lo), float(hi), float(p), resamples)


@dataclass(frozen=True)
class Latency:
    n: int
    p50: float
    p90: float


def latency_summary(seconds: list[float]) -> Latency:
    if not seconds:
        return Latency(0, math.nan, math.nan)
    p50, p90 = np.percentile(np.asarray(seconds, dtype=float), [50, 90])
    return Latency(len(seconds), float(p50), float(p90))
