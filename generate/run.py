"""Generate raw training examples with the teacher.

    python -m generate.run pilot --requests 16                       # synchronous, standard price
    python -m generate.run submit --name gen1 --requests 350         # Message Batches API, 50% price
    python -m generate.run collect --name gen1                       # after the batch has ended

Raw output goes to data/train/raw/<name>.jsonl: one line per request with its
spec, token usage, and the examples returned (unfiltered).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from eval.run_teacher import MODEL, PRICE_INPUT, PRICE_OUTPUT, THINKING, load_env
from generate.prompts import OUTPUT_SCHEMA, build_request
from generate.taxonomy import load_taxonomy, plan_requests, training_schemas
from verifier.datagen import DEFAULT_SEED

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "train" / "raw"
MAX_TOKENS = 4096


def request_params(spec, schemas, patterns, styles) -> dict:
    system, messages = build_request(spec, schemas[spec.schema], patterns[spec.pattern], styles)
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "thinking": THINKING, "system": system,
            "messages": messages, "output_config": {"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}}}


def _record(spec, message=None, error=None) -> dict:
    rec = {**asdict(spec), "examples": [], "input_tokens": 0, "output_tokens": 0, "error": error}
    if message is not None:
        u = message.usage
        rec["input_tokens"], rec["output_tokens"] = u.input_tokens, u.output_tokens
        rec["cache_write_tokens"] = u.cache_creation_input_tokens or 0
        rec["cache_read_tokens"] = u.cache_read_input_tokens or 0
        rec["stop_reason"] = message.stop_reason
        text = next((b.text for b in message.content if b.type == "text"), "")
        try:
            rec["examples"] = json.loads(text)["examples"]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            rec["error"] = f"bad JSON: {e}"
    return rec


def _cost(records: list[dict], batch: bool) -> float:
    """USD at list price; Batch API halves everything. Cache writes 1h TTL = 2x, reads = 0.05x of input."""
    tin = sum(r["input_tokens"] for r in records)
    cw = sum(r.get("cache_write_tokens", 0) for r in records)
    cr = sum(r.get("cache_read_tokens", 0) for r in records)
    tout = sum(r["output_tokens"] for r in records)
    usd = (tin * PRICE_INPUT + cw * 2 * PRICE_INPUT + cr * 0.05 * PRICE_INPUT + tout * PRICE_OUTPUT) / 1e6
    return usd * (0.5 if batch else 1.0)


def log_spend(run: str, records: list[dict], batch: bool, path: Path = ROOT / "results" / "api_spend.log") -> float:
    usd = _cost(records, batch)
    import datetime as dt

    with path.open("a") as f:
        f.write(f"{dt.date.today().isoformat()}\t{run}\t{'batch' if batch else 'standard'}\t"
                f"{len(records)} requests\t${usd:.4f}\n")
    return usd


def run_pilot(n: int, workers: int, name: str) -> Path:
    import anthropic

    load_env()
    styles, pats = load_taxonomy()
    patterns, schemas = {p.id: p for p in pats}, training_schemas()
    # A different seed offset from the main run, so pilot examples aren't repeats of it.
    specs = plan_requests(n, seed=1, prefix=name)
    client = anthropic.Anthropic(max_retries=4)

    def one(spec):
        try:
            return _record(spec, client.messages.create(**request_params(spec, schemas, patterns, styles)))
        except anthropic.APIError as e:
            return _record(spec, error=f"{type(e).__name__}: {e}"[:500])

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(one, specs))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    tin, tout = sum(r["input_tokens"] for r in records), sum(r["output_tokens"] for r in records)
    n_ex = sum(len(r["examples"]) for r in records)
    cost = log_spend(name, records, batch=False)
    print(f"{name}: {len(records)} requests, {sum(bool(r['error']) for r in records)} errors, {n_ex} examples, "
          f"{tin} in / {tout} out tokens, ${cost:.4f} (${cost / max(n_ex, 1):.5f}/example), "
          f"{time.perf_counter() - start:.0f}s")
    return path


def submit(name: str, n: int, seed: int, offset: int) -> Path:
    """Submit requests [offset, offset+n) of the seeded plan as one batch."""
    import anthropic

    load_env()
    styles, pats = load_taxonomy()
    patterns, schemas = {p.id: p for p in pats}, training_schemas()
    specs = plan_requests(offset + n, seed=seed, prefix="gen")[offset:]
    client = anthropic.Anthropic()
    batch = client.messages.batches.create(requests=[
        {"custom_id": s.custom_id, "params": request_params(s, schemas, patterns, styles)} for s in specs])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    state = RAW_DIR / f"{name}.batch.json"
    state.write_text(json.dumps({"batch_id": batch.id, "seed": seed, "offset": offset, "n": n,
                                 "specs": [asdict(s) for s in specs]}, indent=1) + "\n")
    print(f"submitted {name}: batch {batch.id}, {n} requests (plan offset {offset})")
    return state


def collect(name: str) -> Path | None:
    import anthropic
    from generate.taxonomy import RequestSpec

    load_env()
    state = json.loads((RAW_DIR / f"{name}.batch.json").read_text())
    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(state["batch_id"])
    if batch.processing_status != "ended":
        c = batch.request_counts
        print(f"{name}: {batch.processing_status} (processing {c.processing}, succeeded {c.succeeded}, errored {c.errored})")
        return None
    specs = {s["custom_id"]: RequestSpec(**{**s, "styles": tuple(s["styles"]), "focus": tuple(s["focus"])})
             for s in state["specs"]}
    records = {}
    for result in client.messages.batches.results(state["batch_id"]):
        spec = specs[result.custom_id]
        if result.result.type == "succeeded":
            records[result.custom_id] = _record(spec, result.result.message)
        else:
            records[result.custom_id] = _record(spec, error=f"batch result {result.result.type}")
    out = [records[k] for k in sorted(records)]
    path = RAW_DIR / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out))
    cost = log_spend(name, out, batch=True)
    n_ex = sum(len(r["examples"]) for r in out)
    print(f"{name}: {len(out)} requests, {sum(bool(r['error']) for r in out)} errors, {n_ex} examples, "
          f"${cost:.4f} (${cost / max(n_ex, 1):.5f}/example)")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["pilot", "submit", "collect"])
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--offset", type=int, default=0, help="submit: start position in the seeded plan")
    a = ap.parse_args()
    if a.mode == "pilot":
        run_pilot(a.requests, a.workers, a.name)
    elif a.mode == "submit":
        submit(a.name, a.requests, DEFAULT_SEED, a.offset)
    else:
        collect(a.name)


if __name__ == "__main__":
    main()
