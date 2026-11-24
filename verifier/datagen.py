"""Generate deterministic sample data for every schema, in OpenMetrics text format.

Each schema becomes one file, data/generated/<schema>.om, covering a 6-hour
window at a 15s scrape interval. The output is loaded into an isolated
Prometheus TSDB per schema with `promtool tsdb create-blocks-from openmetrics`.

What each metric looks like is controlled by its `sample:` block, and planned
anomalies by the schema's `events:` block (see data/schemas/README.md).

Usage: python -m verifier.datagen [--seed N] [--out DIR] [--schema NAME ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np

from verifier.schema import Metric, Schema, fmt_bound, load_all

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "generated"

DEFAULT_SEED = 20261121
WINDOW_START = 1767571200  # 2026-01-05T00:00:00Z
WINDOW_SECONDS = 6 * 3600
STEP = 15  # scrape interval, seconds
N_STEPS = WINDOW_SECONDS // STEP + 1
OFFSETS = np.arange(N_STEPS) * STEP  # seconds since WINDOW_START
TIMES = WINDOW_START + OFFSETS

# Shared slow traffic wave, so values differ between evaluation timestamps.
WAVE_PERIOD = 4 * 3600
WAVE_AMPLITUDE = 0.25
# Default unevenness for labels without explicit weights: value i gets 1/(i+1)^0.8.
ZIPF_EXPONENT = 0.8

GAUGE_KINDS = ("walk", "ratio", "constant", "timestamp")
EVENT_KINDS = ("restart", "appear", "disappear", "incident")
SAMPLE_KEYS = {
    "counter": {"rate", "weights", "jitter", "modulate", "integer", "sum_over"},
    "histogram": {"rate", "median", "sigma", "weights", "jitter", "modulate"},
    "summary": {"rate", "median", "sigma", "weights", "jitter", "modulate"},
    "gauge": {"kind", "base", "trend", "weights", "jitter", "modulate", "integer", "interval", "max"},
    "info": set(),
}


class DataGenError(ValueError):
    pass


@dataclass(frozen=True)
class Event:
    kind: str
    match: dict[str, str]
    metrics: tuple[str, ...] | None  # None means every metric
    at: int = 0  # step index (restart/appear/disappear)
    start: int = 0  # step index range [start, end) (incident)
    end: int = 0
    factor: float = 1.0

    def applies(self, metric: str, labels: dict[str, str]) -> bool:
        if self.metrics is not None and metric not in self.metrics:
            return False
        return all(labels.get(k) == v for k, v in self.match.items())


@dataclass
class Series:
    """One time series: a sample per step, NaN where the series has no sample."""

    name: str
    labels: dict[str, str]
    values: np.ndarray


def parse_duration(text: str) -> int:
    """'2h37m' -> seconds."""
    text = str(text)
    parts = re.findall(r"(\d+)([hms])", text)
    if not parts or "".join(n + u for n, u in parts) != text:
        raise DataGenError(f"bad duration '{text}'")
    return sum(int(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in parts)


def _step(text: str) -> int:
    seconds = parse_duration(text)
    if seconds % STEP or not 0 <= seconds <= WINDOW_SECONDS:
        raise DataGenError(f"event time '{text}' must be a multiple of {STEP}s inside the window")
    return seconds // STEP


def parse_events(schema: Schema) -> list[Event]:
    names = {m.name for m in schema.metrics}
    events = []
    for raw in schema.events:
        kind = raw.get("kind")
        if kind not in EVENT_KINDS:
            raise DataGenError(f"{schema.name}: event kind must be one of {EVENT_KINDS}")
        match = {str(k): str(v) for k, v in (raw.get("match") or {}).items()}
        metrics = raw.get("metrics")
        if metrics is not None:
            unknown = set(metrics) - names
            if unknown:
                raise DataGenError(f"{schema.name}: event names unknown metrics {sorted(unknown)}")
            metrics = tuple(metrics)
        if kind == "incident":
            start, end = _step(raw["start"]), _step(raw["end"])
            if start >= end:
                raise DataGenError(f"{schema.name}: incident must end after it starts")
            events.append(Event(kind, match, metrics, start=start, end=end, factor=float(raw["factor"])))
        else:
            events.append(Event(kind, match, metrics, at=_step(raw["at"])))
        # An event that matches nothing is almost certainly a typo.
        if not any(events[-1].applies(m.name, ls) for m in schema.metrics for ls in m.label_sets()):
            raise DataGenError(f"{schema.name}: event {raw} matches no series")
    return events


def _rng(seed: int, *parts: str) -> np.random.Generator:
    """Independent stream per series, so editing one schema never changes another."""
    digest = hashlib.sha256("|".join([str(seed), *parts]).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _check_sample(metric: Metric) -> dict:
    sample = metric.sample
    extra = set(sample) - SAMPLE_KEYS[metric.type]
    if extra:
        raise DataGenError(f"{metric.name}: unknown sample keys {sorted(extra)}")
    for label, weights in (sample.get("weights") or {}).items():
        if label not in metric.labels or len(weights) != len(metric.labels[label]):
            raise DataGenError(f"{metric.name}: weights for '{label}' must match its values")
    if "sum_over" in sample and (sample["sum_over"] not in metric.labels or sample.get("integer")):
        raise DataGenError(f"{metric.name}: sum_over must name a label, and the counter must not be integer")
    if metric.type == "gauge" and sample.get("kind", "walk") not in GAUGE_KINDS:
        raise DataGenError(f"{metric.name}: gauge kind must be one of {GAUGE_KINDS}")
    return sample


def _weight(metric: Metric, labels: dict[str, str], uneven: bool) -> float:
    explicit = metric.sample.get("weights") or {}
    w = 1.0
    for label, value in labels.items():
        i = metric.labels[label].index(value)
        if label in explicit:
            w *= explicit[label][i]
        elif uneven:
            w *= 1.0 / (i + 1) ** ZIPF_EXPONENT
    return w


def _incident_factor(events: list[Event], metric: str, labels: dict[str, str]) -> np.ndarray:
    f = np.ones(N_STEPS)
    for e in events:
        if e.kind == "incident" and e.applies(metric, labels):
            f[e.start : e.end] *= e.factor
    return f


def _active(events: list[Event], metric: str, labels: dict[str, str]) -> np.ndarray:
    mask = np.ones(N_STEPS, dtype=bool)
    for e in events:
        if e.kind == "appear" and e.applies(metric, labels):
            mask[: e.at] = False
        elif e.kind == "disappear" and e.applies(metric, labels):
            mask[e.at :] = False
    return mask


def _accumulate(inc: np.ndarray, start: float, resets: list[int], active: np.ndarray) -> np.ndarray:
    """Cumulative counter from per-step increments.

    A series that appears late starts at 0. After a restart the counter starts
    from 0 but already holds the work done since the restart within that scrape
    interval, as a real restarted process would, so rate() loses nothing.
    """
    first = int(np.argmax(active))
    if first > 0:
        start = 0.0
    bounds = sorted({first, *[r for r in resets if r > first]}) + [N_STEPS]
    out = np.full(N_STEPS, np.nan)
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        seg = inc[a:b].astype(float).copy()
        if i == 0:
            seg[0] = 0.0  # first sample of the series is its starting value
        out[a:b] = (start if i == 0 else 0.0) + np.cumsum(seg)
    out[~active] = np.nan
    return out


def _modulation(metric: Metric, phase: float, rng: np.random.Generator) -> np.ndarray:
    if not metric.sample.get("modulate", True):
        return np.ones(N_STEPS)
    wave = 1 + WAVE_AMPLITUDE * np.sin(2 * math.pi * OFFSETS / WAVE_PERIOD + phase)
    return wave * rng.lognormal(0.0, 0.1, N_STEPS)


def _lognormal_cdf(x: float, median: np.ndarray, sigma: float) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf)((math.log(x) - np.log(median)) / (sigma * math.sqrt(2))))


def _gen_counter(metric, labels, ctx) -> list[Series]:
    s, rng = metric.sample, ctx["rng"]
    w = _weight(metric, labels, uneven=True) * rng.lognormal(0.0, s.get("jitter", 0.15))
    rate = s.get("rate", 1.0) * w * _modulation(metric, ctx["phase"], rng) * ctx["factor"]
    integer = s.get("integer", metric.unit not in ("seconds", "ratio"))
    inc = rng.poisson(rate * STEP) if integer else rate * STEP
    start = s.get("rate", 1.0) * w * rng.uniform(3600, 86400)
    values = _accumulate(inc, math.floor(start) if integer else start, ctx["resets"], ctx["active"])
    return [Series(metric.name, labels, values)]


def _gen_counter_shares(metric, label_sets: list[dict], ctxs: list[dict]) -> list[Series]:
    """Counters whose rates across `sum_over` always add up to `rate` (e.g. CPU seconds per mode).

    Real node_exporter guarantees this: each CPU spends exactly one second per
    second across its modes, so `avg(rate(idle))` and `idle / total` agree.
    Each series gets a raw share as usual (weights, jitter, incidents), then
    shares are normalized within each group at every step.
    """
    s = metric.sample
    over, total = s["sum_over"], s.get("rate", 1.0)
    groups: dict[tuple, list[int]] = {}
    for i, labels in enumerate(label_sets):
        groups.setdefault(tuple((k, v) for k, v in labels.items() if k != over), []).append(i)
    out: list[Series | None] = [None] * len(label_sets)
    for members in groups.values():
        raw = []
        for i in members:
            rng, ctx = ctxs[i]["rng"], ctxs[i]
            w = _weight(metric, label_sets[i], uneven=True) * rng.lognormal(0.0, s.get("jitter", 0.15))
            raw.append(w * _modulation(metric, ctx["phase"], rng) * ctx["factor"])
        raw = np.stack(raw)
        shares = raw / raw.sum(axis=0)
        uptime = ctxs[members[0]]["rng"].uniform(3600, 86400)
        for row, i in enumerate(members):
            inc = total * shares[row] * STEP
            start = total * shares[row].mean() * uptime
            values = _accumulate(inc, start, ctxs[i]["resets"], ctxs[i]["active"])
            out[i] = Series(metric.name, label_sets[i], values)
    return out


def _gen_histogram(metric, labels, ctx) -> list[Series]:
    s, rng = metric.sample, ctx["rng"]
    w = _weight(metric, labels, uneven=True) * rng.lognormal(0.0, s.get("jitter", 0.15))
    rate = s.get("rate", 1.0) * w * _modulation(metric, ctx["phase"], rng)
    median = s.get("median", 0.1) * ctx["factor"]  # incidents slow requests down
    sigma = s.get("sigma", 0.6)

    # Split each step's observations across buckets (the last bin is above the top bound).
    cdf = np.stack([_lognormal_cdf(b, median, sigma) for b in metric.buckets] + [np.ones(N_STEPS)], axis=1)
    probs = np.diff(cdf, axis=1, prepend=0.0)
    n = rng.poisson(rate * STEP)
    per_bin = rng.multinomial(n, probs)
    cumulative = np.cumsum(per_bin, axis=1)  # column i = observations <= bucket i

    start_total = math.floor(s.get("rate", 1.0) * w * rng.uniform(3600, 86400))
    start_cdf = cdf[0]
    mean = median * math.exp(sigma**2 / 2)
    sum_inc = n * mean * rng.lognormal(0.0, 0.05, N_STEPS)

    out = []
    bounds = [fmt_bound(b) for b in metric.buckets] + ["+Inf"]
    for i, le in enumerate(bounds):
        start = math.floor(start_total * start_cdf[i])
        values = _accumulate(cumulative[:, i], start, ctx["resets"], ctx["active"])
        out.append(Series(f"{metric.name}_bucket", {**labels, "le": le}, values))
    start_sum = start_total * s.get("median", 0.1) * math.exp(sigma**2 / 2)
    out.append(Series(f"{metric.name}_sum", labels, _accumulate(sum_inc, start_sum, ctx["resets"], ctx["active"])))
    out.append(Series(f"{metric.name}_count", labels, out[len(bounds) - 1].values.copy()))
    return out


def _gen_summary(metric, labels, ctx) -> list[Series]:
    s, rng = metric.sample, ctx["rng"]
    w = _weight(metric, labels, uneven=True) * rng.lognormal(0.0, s.get("jitter", 0.15))
    rate = s.get("rate", 1.0) * w * _modulation(metric, ctx["phase"], rng)
    median = s.get("median", 0.1) * ctx["factor"]
    sigma = s.get("sigma", 0.6)
    noise = rng.lognormal(0.0, 0.05, N_STEPS)  # shared, so quantiles stay ordered
    active = ctx["active"]

    out = []
    for q in metric.quantiles:
        values = median * math.exp(sigma * NormalDist().inv_cdf(q)) * noise
        values[~active] = np.nan
        out.append(Series(metric.name, {**labels, "quantile": fmt_bound(q)}, values))
    n = rng.poisson(rate * STEP)
    start_count = math.floor(s.get("rate", 1.0) * w * rng.uniform(3600, 86400))
    mean = median * math.exp(sigma**2 / 2)
    start_sum = start_count * s.get("median", 0.1) * math.exp(sigma**2 / 2)
    out.append(Series(f"{metric.name}_sum", labels, _accumulate(n * mean * noise, start_sum, ctx["resets"], active)))
    out.append(Series(f"{metric.name}_count", labels, _accumulate(n, start_count, ctx["resets"], active)))
    return out


def _gen_gauge(metric, labels, ctx) -> list[Series]:
    s, rng = metric.sample, ctx["rng"]
    kind = s.get("kind", "walk")
    f = ctx["factor"]
    integer = s.get("integer", kind != "ratio" and metric.unit not in ("seconds", "ratio", None))

    if kind == "timestamp":
        # Last-success time: refreshed every `interval`, frozen while factor is 0.
        interval = s.get("interval", 60)
        last = WINDOW_START - rng.uniform(0, interval)
        values = np.empty(N_STEPS)
        for i, t in enumerate(TIMES):
            if f[i] != 0 and t - last >= interval:
                last = float(t)
            values[i] = math.floor(last)
    elif kind == "constant":
        values = s.get("base", 1.0) * _weight(metric, labels, uneven=False) * f
    else:
        w = _weight(metric, labels, uneven=True) * rng.lognormal(0.0, s.get("jitter", 0.15))
        hours = OFFSETS / 3600
        target = s.get("base", 1.0) * w * _modulation(metric, ctx["phase"], rng) * f
        target = target * (1 + s.get("trend", 0.0) * hours)
        # Small counts fluctuate roughly like Poisson noise, so they don't round to a constant.
        noise = 0.03 * target + (0.5 * np.sqrt(target) if integer else 0.0)
        values = np.empty(N_STEPS)
        x = target[0]
        for i in range(N_STEPS):  # mean-reverting random walk around the target
            x = x + 0.3 * (target[i] - x) + noise[i] * rng.standard_normal()
            values[i] = x
        values = np.clip(values, 0.0, 1.0 if kind == "ratio" else s.get("max", np.inf))

    if integer:
        values = np.round(values)
    values = values.astype(float)
    values[~ctx["active"]] = np.nan
    return [Series(metric.name, labels, values)]


def _gen_info(metric, labels, ctx) -> list[Series]:
    values = np.ones(N_STEPS)
    values[~ctx["active"]] = np.nan
    return [Series(metric.name, labels, values)]


GENERATORS = {
    "counter": _gen_counter,
    "histogram": _gen_histogram,
    "summary": _gen_summary,
    "gauge": _gen_gauge,
    "info": _gen_info,
}


def generate(schema: Schema, seed: int = DEFAULT_SEED) -> dict[str, list[Series]]:
    """Series for every metric in the schema, keyed by metric name."""
    events = parse_events(schema)
    phase = _rng(seed, schema.name, "phase").uniform(0, 2 * math.pi)
    out = {}
    for metric in schema.metrics:
        _check_sample(metric)
        label_sets, ctxs = metric.label_sets(), []
        for labels in label_sets:
            key = ",".join(f"{k}={v}" for k, v in labels.items())
            ctxs.append({
                "rng": _rng(seed, schema.name, metric.name, key),
                "phase": phase,
                "factor": _incident_factor(events, metric.name, labels),
                "active": _active(events, metric.name, labels),
                "resets": [e.at for e in events if e.kind == "restart" and e.applies(metric.name, labels)],
            })
        if metric.type == "counter" and "sum_over" in metric.sample:
            out[metric.name] = _gen_counter_shares(metric, label_sets, ctxs)
            continue
        series = []
        for labels, ctx in zip(label_sets, ctxs):
            series.extend(GENERATORS[metric.type](metric, labels, ctx))
        out[metric.name] = series
    return out


def fmt_value(x: float) -> str:
    return str(int(x)) if float(x).is_integer() and abs(x) < 2**53 else repr(round(float(x), 9))


def fmt_labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    esc = lambda v: v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return "{" + ",".join(f'{k}="{esc(v)}"' for k, v in labels.items()) + "}"


def _family_name(metric: Metric) -> str:
    if metric.type == "counter":
        return metric.name.removesuffix("_total")
    if metric.type == "info":
        return metric.name.removesuffix("_info")
    return metric.name


def to_openmetrics(schema: Schema, data: dict[str, list[Series]]) -> str:
    lines = []
    for metric in schema.metrics:
        family = _family_name(metric)
        lines.append(f"# HELP {family} {metric.help}")
        lines.append(f"# TYPE {family} {metric.type}")
        series = data[metric.name]
        if metric.type in ("histogram", "summary"):
            # Group a labelset's bucket/quantile, _sum and _count lines by timestamp.
            groups: dict[str, list[Series]] = {}
            for s in series:
                base = {k: v for k, v in s.labels.items() if k not in ("le", "quantile")}
                groups.setdefault(fmt_labels(base), []).append(s)
            for members in groups.values():
                rendered = [(m.name + fmt_labels(m.labels), m.values) for m in members]
                for i, t in enumerate(TIMES):
                    for head, values in rendered:
                        if not math.isnan(values[i]):
                            lines.append(f"{head} {fmt_value(values[i])} {t}")
        else:
            for s in series:
                head = s.name + fmt_labels(s.labels)
                for i, t in enumerate(TIMES):
                    if not math.isnan(s.values[i]):
                        lines.append(f"{head} {fmt_value(s.values[i])} {t}")
    lines.append("# EOF")
    return "\n".join(lines) + "\n"


def write_all(out_dir: Path = OUT_DIR, seed: int = DEFAULT_SEED, names: list[str] | None = None) -> dict:
    schemas = load_all()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": seed,
        "window_start": WINDOW_START,
        "window_seconds": WINDOW_SECONDS,
        "step_seconds": STEP,
        "files": {},
    }
    for name in names or sorted(schemas):
        schema = schemas[name]
        data = generate(schema, seed)
        text = to_openmetrics(schema, data)
        path = out_dir / f"{name}.om"
        path.write_text(text)
        manifest["files"][path.name] = {
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "series": sum(len(v) for v in data.values()),
            "samples": text.count("\n") - 1 - 2 * len(schema.metrics),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--schema", action="append", help="only these schemas (repeatable)")
    args = parser.parse_args()
    manifest = write_all(args.out, args.seed, args.schema)
    for name, info in manifest["files"].items():
        print(f"{name}: {info['series']} series, {info['samples']} samples")


if __name__ == "__main__":
    main()
