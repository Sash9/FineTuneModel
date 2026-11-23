"""Load, validate and render the synthetic metric schemas in data/schemas/.

A schema describes one service: the metrics it exposes, their types, and the
label values that appear in the sample data. Each schema is loaded into its own
isolated Prometheus TSDB, so metric names may repeat across schemas.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "data" / "schemas"

METRIC_TYPES = ("counter", "gauge", "histogram", "summary", "info")
METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
# Labels that Prometheus or the metric type itself adds.
RESERVED_LABELS = {"le", "quantile", "job"}
# Units whose name must appear as a suffix component of the metric name.
SUFFIXED_UNITS = {"seconds", "bytes"}


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Metric:
    name: str
    type: str
    help: str
    labels: dict[str, tuple[str, ...]]
    unit: str | None = None
    buckets: tuple[float, ...] = ()
    quantiles: tuple[float, ...] = ()
    # Explicit label combinations. Each entry fixes some labels; labels it
    # leaves out are crossed with all their values. Empty means full product.
    series: tuple[dict[str, str], ...] = ()
    # Sample-data parameters for verifier/datagen.py. Not shown to models.
    sample: dict = field(default_factory=dict, hash=False, compare=False)

    def label_sets(self) -> list[dict[str, str]]:
        """Every label combination that exists in the sample data."""
        entries = self.series or ({},)
        out = []
        for entry in entries:
            free = [label for label in self.labels if label not in entry]
            for combo in itertools.product(*(self.labels[label] for label in free)):
                labels = {**entry, **dict(zip(free, combo))}
                out.append({label: labels[label] for label in self.labels})
        return out

    def series_names(self) -> tuple[str, ...]:
        """Names of the series this metric produces in Prometheus."""
        if self.type == "histogram":
            return (f"{self.name}_bucket", f"{self.name}_sum", f"{self.name}_count")
        if self.type == "summary":
            return (self.name, f"{self.name}_sum", f"{self.name}_count")
        return (self.name,)


@dataclass(frozen=True)
class Schema:
    name: str
    description: str
    metrics: tuple[Metric, ...] = field(default_factory=tuple)
    # Sample-data events (restarts, incidents, ...). Not shown to models.
    events: tuple[dict, ...] = field(default_factory=tuple, hash=False, compare=False)

    def metric(self, name: str) -> Metric:
        for m in self.metrics:
            if m.name == name:
                return m
        raise KeyError(name)

    def series_names(self) -> set[str]:
        return {s for m in self.metrics for s in m.series_names()}

    def label_names(self) -> set[str]:
        names = {label for m in self.metrics for label in m.labels}
        if any(m.type == "histogram" for m in self.metrics):
            names.add("le")
        if any(m.type == "summary" for m in self.metrics):
            names.add("quantile")
        return names

    def render(self) -> str:
        """Plain-text schema description used inside model prompts."""
        lines = [f"Service: {self.name}", f"Description: {self.description}", "", "Metrics:"]
        for m in self.metrics:
            unit = f", unit: {m.unit}" if m.unit else ""
            lines.append(f"- {m.name} ({m.type}{unit}): {m.help}")
            if m.type == "histogram":
                bounds = ", ".join(fmt_bound(b) for b in m.buckets) + ", +Inf"
                lines.append(
                    f"  series: {m.name}_bucket (label le: {bounds}), {m.name}_sum, {m.name}_count"
                )
            elif m.type == "summary":
                qs = ", ".join(fmt_bound(q) for q in m.quantiles)
                lines.append(f"  series: {m.name} (label quantile: {qs}), {m.name}_sum, {m.name}_count")
            for label, values in m.labels.items():
                lines.append(f"  {label}: {', '.join(values)}")
        return "\n".join(lines)


def fmt_bound(x: float) -> str:
    """Canonical `le`/`quantile` label value, as Prometheus 3 stores it ("1.0", "0.05")."""
    return repr(float(x))


def _parse_metric(raw: dict, where: str) -> Metric:
    allowed = {"name", "type", "help", "unit", "labels", "buckets", "quantiles", "series", "sample"}
    extra = set(raw) - allowed
    if extra:
        raise SchemaError(f"{where}: unknown keys {sorted(extra)}")
    for key in ("name", "type", "help"):
        if not raw.get(key):
            raise SchemaError(f"{where}: missing '{key}'")

    name, mtype = raw["name"], raw["type"]
    where = f"{where} ({name})"
    if not METRIC_NAME_RE.match(name):
        raise SchemaError(f"{where}: invalid metric name")
    if mtype not in METRIC_TYPES:
        raise SchemaError(f"{where}: type must be one of {METRIC_TYPES}")

    # Naming conventions that the model is expected to rely on.
    if mtype == "counter" and not name.endswith("_total"):
        raise SchemaError(f"{where}: counter names must end in _total")
    if mtype != "counter" and name.endswith("_total"):
        raise SchemaError(f"{where}: only counters may end in _total")
    if mtype == "info" and not name.endswith("_info"):
        raise SchemaError(f"{where}: info metric names must end in _info")
    if name.endswith(("_bucket", "_sum", "_count")):
        raise SchemaError(f"{where}: name must not use a histogram/summary series suffix")
    unit = raw.get("unit")
    if unit in SUFFIXED_UNITS and f"_{unit}" not in name:
        raise SchemaError(f"{where}: unit '{unit}' must appear in the name")

    labels: dict[str, tuple[str, ...]] = {}
    for label, values in (raw.get("labels") or {}).items():
        if not LABEL_NAME_RE.match(label) or label.startswith("__"):
            raise SchemaError(f"{where}: invalid label name '{label}'")
        if label in RESERVED_LABELS:
            raise SchemaError(f"{where}: label '{label}' is reserved")
        if not values:
            raise SchemaError(f"{where}: label '{label}' has no values")
        values = tuple(str(v) for v in values)
        if len(set(values)) != len(values):
            raise SchemaError(f"{where}: label '{label}' has duplicate values")
        labels[label] = values

    buckets = tuple(float(b) for b in raw.get("buckets") or ())
    quantiles = tuple(float(q) for q in raw.get("quantiles") or ())
    if mtype == "histogram":
        if len(buckets) < 3:
            raise SchemaError(f"{where}: histograms need at least 3 buckets")
        if any(b <= 0 for b in buckets) or list(buckets) != sorted(set(buckets)):
            raise SchemaError(f"{where}: buckets must be positive and strictly increasing")
    elif buckets:
        raise SchemaError(f"{where}: only histograms have buckets")
    if mtype == "summary":
        if not quantiles or any(not 0 < q < 1 for q in quantiles):
            raise SchemaError(f"{where}: summaries need quantiles in (0, 1)")
        if list(quantiles) != sorted(set(quantiles)):
            raise SchemaError(f"{where}: quantiles must be strictly increasing")
    elif quantiles:
        raise SchemaError(f"{where}: only summaries have quantiles")

    series = []
    for entry in raw.get("series") or ():
        entry = {str(k): str(v) for k, v in entry.items()}
        for label, value in entry.items():
            if value not in labels.get(label, ()):
                raise SchemaError(f"{where}: series entry {entry} uses unknown {label}={value}")
        series.append(entry)
    if len({tuple(sorted(e.items())) for e in series}) != len(series):
        raise SchemaError(f"{where}: duplicate series entries")

    sample = raw.get("sample") or {}
    if not isinstance(sample, dict):
        raise SchemaError(f"{where}: 'sample' must be a mapping")

    return Metric(name, mtype, raw["help"], labels, unit, buckets, quantiles, tuple(series), sample)


def load_schema(path: Path) -> Schema:
    raw = yaml.safe_load(path.read_text())
    where = path.name
    if not isinstance(raw, dict):
        raise SchemaError(f"{where}: expected a mapping")
    if raw.get("name") != path.stem:
        raise SchemaError(f"{where}: 'name' must equal the file name stem")
    if not raw.get("description"):
        raise SchemaError(f"{where}: missing 'description'")
    metrics = tuple(_parse_metric(m, where) for m in raw.get("metrics") or ())
    if not metrics:
        raise SchemaError(f"{where}: no metrics")

    events = tuple(raw.get("events") or ())
    if not all(isinstance(e, dict) for e in events):
        raise SchemaError(f"{where}: each event must be a mapping")
    schema = Schema(raw["name"], raw["description"], metrics, events)
    names = [m.name for m in metrics]
    if len(set(names)) != len(names):
        raise SchemaError(f"{where}: duplicate metric names")
    series = [s for m in metrics for s in m.series_names()]
    if len(set(series)) != len(series):
        raise SchemaError(f"{where}: two metrics produce the same series name")
    return schema


def load_all(schema_dir: Path = SCHEMA_DIR) -> dict[str, Schema]:
    schemas = [load_schema(p) for p in sorted(schema_dir.glob("*.yaml"))]
    return {s.name: s for s in schemas}
