"""Taxonomy, request plan and generation prompt."""

import collections
import re

from generate.prompts import SHARED_TEMPLATE, SYSTEM, TASK_TEMPLATE, build_request
from generate.taxonomy import (
    EXAMPLES_PER_REQUEST, TAXONOMY_PATH, applicable_pairs, load_taxonomy, plan_requests, schema_features,
    training_schemas,
)
from verifier.split import HELDOUT_SCHEMAS, TEST_PATH, load_jsonl

STYLES, PATTERNS = load_taxonomy()
SCHEMAS = training_schemas()


def test_heldout_schemas_never_used():
    assert not set(SCHEMAS) & set(HELDOUT_SCHEMAS)
    assert not {s.schema for s in plan_requests(500)} & set(HELDOUT_SCHEMAS)


def test_every_pattern_applies_somewhere():
    used = {p for _, p in applicable_pairs(PATTERNS, SCHEMAS)}
    assert used == {p.id for p in PATTERNS}


def test_requirements_respected():
    by_id = {p.id: p for p in PATTERNS}
    for spec in plan_requests(500):
        assert set(by_id[spec.pattern].requires) <= schema_features(SCHEMAS[spec.schema])


def test_plan_deterministic_and_balanced():
    a, b = plan_requests(600), plan_requests(600)
    assert a == b and a != plan_requests(600, seed=7)
    counts = collections.Counter((s.schema, s.pattern) for s in a)
    assert max(counts.values()) - min(counts.values()) <= 1  # round-robin over pairs
    assert len({s.custom_id for s in a}) == 600


def test_styles_balanced_within_request():
    for spec in plan_requests(50):
        c = collections.Counter(spec.styles)
        assert len(spec.styles) == EXAMPLES_PER_REQUEST and set(c) == set(STYLES) and max(c.values()) == 2


def test_prompt_contents_and_cache_breakpoint():
    spec = plan_requests(1)[0]
    patterns = {p.id: p for p in PATTERNS}
    system, messages = build_request(spec, SCHEMAS[spec.schema], patterns[spec.pattern], STYLES)
    shared, task = messages[0]["content"]
    assert shared["cache_control"]["type"] == "ephemeral"
    assert SCHEMAS[spec.schema].render() in shared["text"] and "Conventions" in shared["text"]
    assert patterns[spec.pattern].description in task["text"] and "cache_control" not in task


def test_no_test_set_text_in_generation_inputs():
    """Contamination guard: no test question or gold query appears in the taxonomy or prompts."""
    inputs = " ".join([TAXONOMY_PATH.read_text(), SYSTEM, SHARED_TEMPLATE, TASK_TEMPLATE]).lower()
    norm = lambda s: re.sub(r"\s+", " ", s.lower())  # noqa: E731
    text = norm(inputs)
    for r in load_jsonl(TEST_PATH):
        assert norm(r["question"]) not in text, r["id"]
        assert norm(r["gold"]) not in text, r["id"]
