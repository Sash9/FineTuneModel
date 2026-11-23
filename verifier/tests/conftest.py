"""Shared fixtures: sample data for a few schemas, served by real Prometheus."""

import pytest

from verifier import datagen
from verifier.prom import PROM_DIR, PromPool
from verifier.schema import load_all

# Servers start lazily, so generating every schema costs only a few seconds.
TEST_SCHEMAS = sorted(load_all())

needs_prometheus = pytest.mark.skipif(
    not (PROM_DIR / "prometheus").exists(), reason="prometheus not installed (make prometheus)"
)


@pytest.fixture(scope="session")
def dirs(tmp_path_factory):
    """Generate test schemas into a temp dir, independent of `make data`."""
    gen = tmp_path_factory.mktemp("generated")
    datagen.write_all(gen, names=TEST_SCHEMAS)
    return gen, tmp_path_factory.mktemp("tsdb")


@pytest.fixture(scope="session")
def pool(dirs):
    gen, tsdb = dirs
    with PromPool(gen, tsdb) as p:
        yield p
