"""Checks that the pinned toolchain is installed."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROM_DIR = ROOT / ".tools" / "prometheus"
PINNED = "3.15.1"


def _version(binary: str) -> str:
    out = subprocess.run(
        [str(PROM_DIR / binary), "--version"], capture_output=True, text=True, check=True
    )
    return out.stdout + out.stderr


def test_prometheus_pinned_version():
    assert f"version {PINNED}" in _version("prometheus")


def test_promtool_pinned_version():
    assert f"version {PINNED}" in _version("promtool")
