"""Greedy generation with a Hugging Face model (optionally plus a LoRA adapter).

Self-contained on purpose (no imports from this repo): the same file runs on
a laptop for dev tuning and inside the Colab notebook built by
eval/make_notebook.py. Input is a prompts file from eval/export_prompts.py;
output is a predictions JSONL plus .meta.json in the format of eval/predictions.py.

    python -m eval.run_hf --prompts results/colab/prompts_dev.jsonl --out results/predictions/base_dev

Decoding: greedy (do_sample=False), batch size 1, max 256 new tokens. One
warm-up generation is excluded from timing. Latency is wall-clock per question
around tokenization + generate + decode.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import time
from pathlib import Path

MAX_NEW_TOKENS = 256


def _device(force: str | None = None):
    import torch

    if force == "cpu":  # e.g. macOS versions whose Metal lacks APIs newer torch builds need
        return "cpu", torch.bfloat16, f"CPU ({platform.processor() or platform.machine()})"
    if torch.cuda.is_available():
        return "cuda", torch.float16, torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "mps", torch.float16, f"Apple MPS ({platform.machine()})"
    return "cpu", torch.float32, f"CPU ({platform.processor() or platform.machine()})"


def generate_all(model_id: str, prompts: list[dict], adapter: str | None = None, limit: int | None = None,
                 device: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype, hardware = _device(device)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).to(device)
    model.eval()

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    def one(messages):
        start = time.perf_counter()
        # return_dict=True gives the same shape in transformers 4.x and 5.x.
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model.generate(ids, attention_mask=mask, do_sample=False,
                                 max_new_tokens=MAX_NEW_TOKENS, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        sync()
        new = out[0, ids.shape[1]:]
        text = tok.decode(new, skip_special_tokens=True)
        return text, int(ids.shape[1]), int(new.shape[0]), time.perf_counter() - start

    prompts = prompts[:limit] if limit else prompts
    one(prompts[0]["messages"])  # warm-up, not timed
    records, started = [], time.perf_counter()
    for i, p in enumerate(prompts, 1):
        text, n_in, n_out, secs = one(p["messages"])
        records.append({"id": p["id"], "raw": text, "input_tokens": n_in, "output_tokens": n_out,
                        "latency_s": round(secs, 4), "error": None})
        if i % 20 == 0 or i == len(prompts):
            print(f"{i}/{len(prompts)} done", flush=True)
    meta = {
        "model": model_id, "adapter": adapter, "backend": "hf", "n": len(records),
        "date": dt.date.today().isoformat(), "hardware": hardware, "device": device, "dtype": str(dtype),
        "wall_clock_s": round(time.perf_counter() - started, 2),
        "settings": {"decoding": "greedy", "batch_size": 1, "max_new_tokens": MAX_NEW_TOKENS},
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
    }
    return records, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Greedy generation with a HF model.")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output path without extension")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    a = ap.parse_args()

    lines = a.prompts.read_text().splitlines()
    header, prompts = json.loads(lines[0]), [json.loads(l) for l in lines[1:] if l.strip()]
    records, meta = generate_all(a.model, prompts, a.adapter, a.limit, None if a.device == "auto" else a.device)
    meta.update({"split": header["split"], "prompt_hash": header["prompt_hash"], "run": a.out.name})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"wrote {a.out.with_suffix('.jsonl')} ({len(records)} records, {meta['wall_clock_s']}s, {meta['hardware']})")


if __name__ == "__main__":
    main()
