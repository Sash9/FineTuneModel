"""Load the pattern taxonomy and plan generation requests.

A request asks the teacher for EXAMPLES_PER_REQUEST examples of one pattern on
one training schema, each with an assigned phrasing style, plus a few "focus"
metrics so repeated requests for the same pair stay diverse. Requests are spread
evenly over every applicable (schema, pattern) pair with a seeded shuffle.
Held-out schemas are never used.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from verifier.datagen import DEFAULT_SEED
from verifier.items import TAGS
from verifier.schema import Schema, load_all
from verifier.split import HELDOUT_SCHEMAS

TAXONOMY_PATH = Path(__file__).resolve().parent / "taxonomy.yaml"
EXAMPLES_PER_REQUEST = 10
FOCUS_METRICS = 2
REQUIREMENTS = {"counter", "gauge", "histogram", "summary", "info", "timestamp"}


@dataclass(frozen=True)
class Pattern:
    id: str
    tags: tuple[str, ...]
    requires: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class RequestSpec:
    custom_id: str
    schema: str
    pattern: str
    styles: tuple[str, ...]
    focus: tuple[str, ...]


def load_taxonomy(path: Path = TAXONOMY_PATH) -> tuple[dict[str, str], list[Pattern]]:
    raw = yaml.safe_load(path.read_text())
    styles = raw["styles"]
    patterns = []
    for p in raw["patterns"]:
        pat = Pattern(p["id"], tuple(p["tags"]), tuple(p.get("requires") or ()), " ".join(p["description"].split()))
        if set(pat.tags) - set(TAGS) or set(pat.requires) - REQUIREMENTS:
            raise ValueError(f"pattern {pat.id}: unknown tags or requirements")
        patterns.append(pat)
    if len({p.id for p in patterns}) != len(patterns):
        raise ValueError("duplicate pattern ids")
    return styles, patterns


def schema_features(schema: Schema) -> set[str]:
    feats = {m.type for m in schema.metrics}
    if any(m.type == "gauge" and m.name.endswith("_timestamp_seconds") for m in schema.metrics):
        feats.add("timestamp")
    return feats


def training_schemas() -> dict[str, Schema]:
    return {n: s for n, s in load_all().items() if n not in HELDOUT_SCHEMAS}


def applicable_pairs(patterns: list[Pattern], schemas: dict[str, Schema]) -> list[tuple[str, str]]:
    return [(s, p.id) for s in sorted(schemas) for p in patterns
            if set(p.requires) <= schema_features(schemas[s])]


def plan_requests(n_requests: int, seed: int = DEFAULT_SEED, prefix: str = "gen") -> list[RequestSpec]:
    styles, patterns = load_taxonomy()
    schemas = training_schemas()
    pairs = applicable_pairs(patterns, schemas)
    rng = random.Random(seed)
    style_names = sorted(styles)
    specs = []
    order: list[tuple[str, str]] = []
    while len(order) < n_requests:  # every pair once per round, in a fresh random order
        round_ = pairs[:]
        rng.shuffle(round_)
        order += round_
    for i, (schema, pattern) in enumerate(order[:n_requests]):
        # Each style appears EXAMPLES_PER_REQUEST / len(styles) times, in random order.
        slots = (style_names * (EXAMPLES_PER_REQUEST // len(style_names) + 1))[:EXAMPLES_PER_REQUEST]
        rng.shuffle(slots)
        metrics = sorted(m.name for m in schemas[schema].metrics)
        focus = tuple(sorted(rng.sample(metrics, min(FOCUS_METRICS, len(metrics)))))
        specs.append(RequestSpec(f"{prefix}-{i:05d}", schema, pattern, tuple(slots), focus))
    return specs
