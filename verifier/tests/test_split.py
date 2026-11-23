"""The sealed test set must stay sealed, disjoint from dev, and reproducible."""

import hashlib

import pytest

from verifier.items import CORE_TAGS
from verifier.skeleton import Parser
from verifier.split import (
    CHECKSUM_PATH, DEV_PATH, HELDOUT_SCHEMAS, MIN_TEST_PER_TAG, TEST_PATH, _jsonl, load_jsonl, make_split,
    verify_test_checksum,
)
from verifier.tests.conftest import needs_prometheus

TEST, DEV = load_jsonl(TEST_PATH), load_jsonl(DEV_PATH)


def test_checksum_sealed():
    assert verify_test_checksum() == CHECKSUM_PATH.read_text().split()[0]


def test_required_fields():
    for r in TEST + DEV:
        assert {"id", "schema", "question", "gold", "tags", "skeleton_hash"} <= r.keys()


def test_no_shared_skeletons_or_ids():
    assert not {r["skeleton_hash"] for r in TEST} & {r["skeleton_hash"] for r in DEV}
    assert not {r["id"] for r in TEST} & {r["id"] for r in DEV}


def test_heldout_schemas_only_in_test():
    assert not [r for r in DEV if r["schema"] in HELDOUT_SCHEMAS]
    for r in TEST:
        assert r["axis"] == ("unseen_schema" if r["schema"] in HELDOUT_SCHEMAS else "in_schema")


def test_sizes_and_tag_coverage():
    assert 190 <= len(TEST) <= 220 and 55 <= len(DEV) <= 65
    for tag in CORE_TAGS:
        assert sum(tag in r["tags"] for r in TEST) >= MIN_TEST_PER_TAG, tag


@needs_prometheus
def test_split_reproducible(tmp_path):
    """Re-running the split from the question pool gives the sealed file byte for byte."""
    with Parser(tmp_path / "parser") as parser:
        test, dev = make_split(parser)
    assert hashlib.sha256(_jsonl(test).encode()).hexdigest() == verify_test_checksum()
    assert _jsonl(dev) == DEV_PATH.read_text()
