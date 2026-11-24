"""Run the teacher (Anthropic API) on a split and write a prediction file.

    python -m eval.run_teacher --split dev
    python -m eval.run_teacher --split test --purpose "phase 2 baseline"

Settings: thinking off (`between_tools`), default sampling (Sonnet 5.5 rejects
non-default temperature, so runs are not bit-for-bit repeatable; every raw
output is saved). Prices are list prices recorded with the run date.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.data import git_commit, load_split
from eval.predictions import write_run
from eval.prompt import build_messages, parse_output, prompt_hash
from verifier.schema import load_all

ROOT = Path(__file__).resolve().parents[1]

MODEL = "claude-sonnet-5-5"
# USD per million tokens, Anthropic list price on the run date.
PRICE_INPUT, PRICE_OUTPUT = 2.00, 10.00
MAX_TOKENS = 1024
THINKING = {"type": "between_tools"}  # thinking off


def load_env(path: Path = ROOT / ".env") -> None:
    """Set variables from .env without overriding the real environment."""
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())


def _ask(client, schema, record: dict) -> dict:
    import anthropic

    system, user = build_messages(schema, record["question"])
    out = {"id": record["id"], "raw": "", "parsed": "", "input_tokens": 0, "output_tokens": 0,
           "latency_s": None, "error": None}
    start = time.perf_counter()
    try:
        r = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, thinking=THINKING,
                                   system=system["content"], messages=[user])
        out["latency_s"] = round(time.perf_counter() - start, 4)
        out["input_tokens"], out["output_tokens"] = r.usage.input_tokens, r.usage.output_tokens
        out["stop_reason"] = r.stop_reason
        out["raw"] = "".join(b.text for b in r.content if b.type == "text")
        out["parsed"] = parse_output(out["raw"])
    except anthropic.APIError as e:
        out["error"] = f"{type(e).__name__}: {e}"[:500]
    return out


def run(split: str, purpose: str | None, limit: int | None, workers: int, run_name: str | None) -> Path:
    import anthropic

    load_env()
    records = load_split(split, purpose)[:limit]
    schemas = load_all()
    client = anthropic.Anthropic(max_retries=4)
    started = dt.datetime.now(dt.timezone.utc)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        preds = list(pool.map(lambda r: _ask(client, schemas[r["schema"]], r), records))
    tokens_in = sum(p["input_tokens"] for p in preds)
    tokens_out = sum(p["output_tokens"] for p in preds)
    meta = {
        "model": MODEL, "backend": "anthropic", "split": split, "n": len(preds), "purpose": purpose,
        "prompt_hash": prompt_hash(), "git_commit": git_commit(), "date": started.date().isoformat(),
        "settings": {"max_tokens": MAX_TOKENS, "thinking": THINKING, "sampling": "API default"},
        "price_per_mtok": {"input": PRICE_INPUT, "output": PRICE_OUTPUT},
        "tokens": {"input": tokens_in, "output": tokens_out},
        "cost_usd": round((tokens_in * PRICE_INPUT + tokens_out * PRICE_OUTPUT) / 1e6, 6),
        "errors": sum(p["error"] is not None for p in preds),
        "concurrency": workers,
    }
    name = run_name or f"teacher_{split}"
    path = write_run(name, preds, meta)
    print(f"{name}: {len(preds)} predictions, {meta['errors']} errors, "
          f"{tokens_in} in / {tokens_out} out tokens, ${meta['cost_usd']:.4f}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--purpose", help="required for --split test; written to results/test_runs.log")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-name")
    a = ap.parse_args()
    run(a.split, a.purpose, a.limit, a.workers, a.run_name)


if __name__ == "__main__":
    main()
