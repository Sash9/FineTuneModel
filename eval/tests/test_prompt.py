"""Prompt rendering and output parsing."""

import pytest

from eval.prompt import build_messages, conventions_text, frozen_hash, parse_output, prompt_hash
from verifier.schema import load_all
from verifier.split import DEV_PATH, TEST_PATH, load_jsonl

SCHEMAS = load_all()
GOLDS = [r["gold"] for r in load_jsonl(DEV_PATH) + load_jsonl(TEST_PATH)]


def test_messages_contain_schema_conventions_and_question():
    msgs = build_messages(SCHEMAS["checkout_api"], "is checkout slow right now?")
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert SCHEMAS["checkout_api"].render() in user
    assert "Question: is checkout slow right now?" in user
    assert 'status `5xx` (`status=~"5.."`)' in user


def test_conventions_parsed_from_markdown():
    lines = conventions_text().splitlines()
    assert len(lines) == 12 and all(l.startswith("- ") for l in lines)
    assert not any("Wording" in l or "---" in l for l in lines)


def test_prompt_has_no_sample_data_settings():
    """Data-generation parameters (sample/events) must never leak into prompts."""
    for schema in SCHEMAS.values():
        user = build_messages(schema, "q")[1]["content"]
        assert "incident" not in user and "weights" not in user and "jitter" not in user


Q = 'sum by (route) (rate(http_requests_total{status=~"5.."}[5m]))'


@pytest.mark.parametrize(
    "raw, expected",
    [
        (Q, Q),
        (f"  {Q}  \n", Q),
        (f"```promql\n{Q}\n```", Q),
        (f"```\n{Q}\n```", Q),
        (f"Here is the query:\n```promql\n{Q}\n```\nThis sums the 5xx rate per route.", Q),
        ("```promql\nsum by (route) (\n  rate(http_requests_total[5m])\n)\n```",
         "sum by (route) ( rate(http_requests_total[5m]) )"),
        (f"PromQL: {Q}", Q),
        (f"Query: `{Q}`", Q),
        (f"`{Q}`", Q),
        (f"{Q};", Q),
        ("sum by (route) (\n  rate(http_requests_total[5m])\n)\nThat's the per-route rate.",
         "sum by (route) ( rate(http_requests_total[5m]) )"),
        (f"{Q}\nExplanation: rate per route.", Q),
        ("", ""),
        ("   \n  ", ""),
    ],
)
def test_parse_output(raw, expected):
    assert parse_output(raw) == expected


@pytest.mark.parametrize("wrap", ["{}", "```promql\n{}\n```", "PromQL: {}", "{}\n"])
def test_every_gold_survives_parsing(wrap):
    for gold in GOLDS:
        assert parse_output(wrap.format(gold)) == gold


def test_prompt_hash_stable_and_frozen():
    assert prompt_hash() == prompt_hash()
    frozen = frozen_hash()
    if frozen is not None:  # after Phase 2 tuning the prompt must not change
        assert prompt_hash() == frozen, "prompt or parser changed after freezing"
