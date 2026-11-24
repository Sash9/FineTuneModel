"""Each filter step drops exactly the examples it should."""

import pytest

from generate.filter import jaccard, max_similarity, near_dup_threshold, normalize_question, run_filters, shingles
from verifier.skeleton import Parser
from verifier.split import DEV_PATH, TEST_PATH, load_jsonl
from verifier.tests.conftest import needs_prometheus

TEST, DEV = load_jsonl(TEST_PATH), load_jsonl(DEV_PATH)


def ex(i, query, question=None, schema="checkout_api"):
    return {"id": f"t-{i}", "source": "unit", "schema": schema, "pattern": "rate_total", "tags": ["rate"],
            "style": "terse", "question": question or f"unit question number {i} about checkout traffic",
            "query": query}


def test_similarity_helpers():
    assert normalize_question("What's the p99, NOW?") == "what s the p99 now"
    a = shingles("how many requests hit the checkout api")
    assert jaccard(a, a) == 1.0 and jaccard(a, shingles("completely different words here")) == 0.0
    assert max_similarity("x", []) == 0.0


def test_threshold_is_max_dev_similarity():
    test_sh = [shingles(r["question"]) for r in TEST]
    t = near_dup_threshold(DEV, test_sh)
    assert 0 < t < 1
    assert any(max_similarity(r["question"], test_sh) == t for r in DEV)


@needs_prometheus
def test_filter_steps(pool, tmp_path):
    test_item = next(r for r in TEST if r["schema"] == "checkout_api" and "sum(" in r["gold"])
    examples = [
        ex(0, 'sum by (method, status) (rate(http_requests_total{route="/cart"}[7m]))'),  # kept
        ex(1, "sum(rate(http_requests_total[5m])"),                                       # parse
        ex(2, 'max(active_connections{instance="nope"}) * 3'),                             # nontrivial (empty)
        ex(3, "sum by (pod) (active_connections)"),                                         # schema (unknown label, still non-empty)
        ex(4, test_item["gold"]),                                                          # exact (test gold)
        ex(5, 'sum by (method, status) (rate(http_requests_total{route="/cart"}[7m]))'),  # dedupe (same as 0)
        ex(6, "x", question=TEST[0]["question"]),                                          # parse ('x' parses? no metric)
    ]
    examples[5]["question"] = examples[0]["question"]
    examples[6]["query"] = 'sum by (method, status, route) (rate(http_requests_total[9m]))'  # exact (test question)
    with Parser(tmp_path / "p") as parser:
        kept, funnel, _, drops, _ = run_filters(examples, pool, parser, TEST, DEV)
    assert [k["id"] for k in kept["filtered"]] == ["t-0"]
    assert {e["id"] for e, _ in drops["parse"]} == {"t-1"}
    assert {e["id"] for e, _ in drops["nontrivial"]} == {"t-2"}
    assert {e["id"] for e, _ in drops["schema"]} == {"t-3"}
    assert {e["id"] for e, _ in drops["exact"]} == {"t-4", "t-6"}
    assert {e["id"] for e, _ in drops["dedupe"]} == {"t-5"}
    # Ablation C skips execution checks, so the empty and unknown-label examples survive there.
    assert {k["id"] for k in kept["unfiltered"]} == {"t-0", "t-2", "t-3"}
    assert funnel["filtered"]["generated"] == funnel["unfiltered"]["generated"] == 7


@needs_prometheus
def test_test_skeleton_dropped(pool, tmp_path):
    """Same skeleton as a test item but different names and values: structural decontamination."""
    with Parser(tmp_path / "p") as parser:
        item = next(r for r in TEST if r["schema"] == "checkout_api"
                    and parser.skeleton(r["gold"]) == "sum by (L) (rate(M[D]))")
        q = "sum by (status) (rate(http_requests_total[13m]))"
        assert parser.skeleton_hash(q) == item["skeleton_hash"]
        kept, _, _, drops, _ = run_filters([ex(0, q)], pool, parser, TEST, DEV)
    assert not kept["filtered"] and not kept["unfiltered"]
    assert [e["id"] for e, _ in drops["skeleton"]] == ["t-0"]
