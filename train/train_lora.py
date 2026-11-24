"""QLoRA fine-tuning with loss on the completion only.

Self-contained on purpose (no imports from this repo): the Colab notebook built
by train/make_notebook.py embeds this file verbatim.

    python train_lora.py --train train_B.jsonl --dev prompts_dev.jsonl --out run_B

Training rows are {"id", "messages": [system, user, assistant]} from
train/make_sets.py; the prompt is exactly the eval prompt. Prompt tokens are
masked (-100), so the loss covers only the assistant turn, including its
end-of-turn token. At EVALS evenly spaced points the adapter is saved and the
dev prompts are answered greedily; those answers are scored locally to choose
the checkpoint (dev set only).

Outputs in --out:
  step-<n>/                adapter (PEFT) + dev_predictions.jsonl
  train_meta.json          config, data hash, hardware, versions, wall-clock, loss curve
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import time
from pathlib import Path

DEFAULTS = {
    "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "epochs": 2, "lr": 2e-4, "r": 16, "alpha": 32, "dropout": 0.05, "max_len": 1024,
    "batch": 4, "grad_accum": 4, "warmup_ratio": 0.03, "seed": 20261121, "evals": 4,
}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GEN_BATCH = 16
MAX_NEW_TOKENS = 256


def encode(tok, messages: list[dict], max_len: int) -> dict | None:
    """input_ids and labels with the prompt masked; None if longer than max_len."""
    prompt = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template: prompt is not a prefix of the full conversation")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[: len(p_ids)] != p_ids:
        raise ValueError("prompt tokenizes differently inside the full conversation")
    if len(f_ids) > max_len:
        return None
    return {"input_ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):]}


def collate(batch: list[dict], pad_id: int):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def generate_dev(model, tok, prompts: list[dict]) -> list[dict]:
    """Greedy answers for the dev prompts, batched with left padding."""
    import torch

    model.eval()
    side, tok.padding_side = tok.padding_side, "left"
    out = []
    try:
        for i in range(0, len(prompts), GEN_BATCH):
            chunk = prompts[i : i + GEN_BATCH]
            texts = [tok.apply_chat_template(p["messages"], add_generation_prompt=True, tokenize=False) for p in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            start = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            secs = (time.perf_counter() - start) / len(chunk)
            for p, row in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
                text = tok.decode(row, skip_special_tokens=True)
                out.append({"id": p["id"], "raw": text, "input_tokens": None,
                            "output_tokens": int((row != (tok.pad_token_id or tok.eos_token_id)).sum()),
                            "latency_s": round(secs, 4), "error": None})
    finally:
        tok.padding_side = side
        model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="QLoRA fine-tuning with completion-only loss.")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True, help="prompts_dev.jsonl from eval/export_prompts.py")
    ap.add_argument("--out", type=Path, required=True)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--no-quant", action="store_true", help="skip 4-bit loading (CPU smoke tests)")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke tests)")
    ap.add_argument("--dev-limit", type=int, help="answer only the first N dev prompts (smoke tests)")
    ap.add_argument("--label", default="", help="free-text run label recorded in train_meta.json")
    a = ap.parse_args()

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    transformers.set_seed(a.seed)
    cuda = torch.cuda.is_available()
    hardware = torch.cuda.get_device_name(0) if cuda else f"CPU ({platform.machine()})"

    raw = a.train.read_bytes()
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    dev_lines = a.dev.read_text().splitlines()
    dev_header = json.loads(dev_lines[0])
    dev_prompts = [json.loads(l) for l in dev_lines[1:] if l.strip()][: a.dev_limit]

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    encoded = [encode(tok, r["messages"], a.max_len) for r in rows]
    dataset = [e for e in encoded if e is not None]
    dropped = len(encoded) - len(dataset)

    if a.no_quant:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    else:
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, torch_dtype=torch.float16,
                                                     device_map={"": 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()

    steps_per_epoch = math.ceil(len(dataset) / (a.batch * a.grad_accum))
    total_steps = a.max_steps if a.max_steps > 0 else steps_per_epoch * a.epochs
    eval_steps = sorted({max(1, round(total_steps * k / a.evals)) for k in range(1, a.evals + 1)})
    a.out.mkdir(parents=True, exist_ok=True)
    evals: list[dict] = []

    class DevEval(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step in eval_steps:
                d = a.out / f"step-{state.global_step}"
                model.save_pretrained(d)
                t0 = time.perf_counter()
                preds = generate_dev(model, tok, dev_prompts)
                (d / "dev_predictions.jsonl").write_text(
                    "".join(json.dumps(p, sort_keys=True) + "\n" for p in preds))
                meta = {"model": a.model, "adapter": d.name, "backend": "hf", "split": "dev",
                        "n": len(preds), "prompt_hash": dev_header["prompt_hash"], "hardware": hardware,
                        "date": dt.date.today().isoformat(), "settings": {"decoding": "greedy", "4bit": not a.no_quant}}
                (d / "dev_predictions.meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
                evals.append({"step": state.global_step, "epoch": state.epoch, "dir": d.name,
                              "gen_seconds": round(time.perf_counter() - t0, 1)})
                print(f"step {state.global_step}/{total_steps}: saved {d.name}, answered {len(preds)} dev prompts",
                      flush=True)

    args = TrainingArguments(
        output_dir=str(a.out / "trainer"), num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, round(total_steps * a.warmup_ratio)),  # explicit count: works in transformers 4.x and 5.x
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        fp16=cuda, logging_steps=10, save_strategy="no", report_to=[], seed=a.seed, data_seed=a.seed,
        gradient_checkpointing=not a.no_quant, optim="paged_adamw_8bit" if not a.no_quant else "adamw_torch",
        remove_unused_columns=False, dataloader_drop_last=False,
        use_cpu=not cuda,  # never Apple MPS: its backend crashes on macOS 14 with this torch build
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      data_collator=lambda b: collate(b, tok.pad_token_id), callbacks=[DevEval()])
    start = time.perf_counter()
    result = trainer.train()
    wall = time.perf_counter() - start

    meta = {
        "label": a.label, "config": {k: getattr(a, k) for k in DEFAULTS}, "target_modules": TARGET_MODULES,
        "quantization": None if a.no_quant else "4-bit nf4, double quant, fp16 compute",
        "train_file": a.train.name, "train_sha256": hashlib.sha256(raw).hexdigest(), "train_rows": len(rows),
        "dropped_too_long": dropped, "trainable_params": trainable, "total_params": total,
        "steps": total_steps, "steps_per_epoch": steps_per_epoch, "eval_points": evals,
        "hardware": hardware, "wall_clock_s": round(wall, 1), "train_runtime_s": result.metrics.get("train_runtime"),
        "final_train_loss": result.metrics.get("train_loss"), "date": dt.date.today().isoformat(),
        "dev_prompt_hash": dev_header["prompt_hash"],
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": __import__("peft").__version__},
        "log_history": trainer.state.log_history,
    }
    (a.out / "train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n")
    print(f"done: {total_steps} steps in {wall / 60:.1f} min on {hardware}; {dropped} rows dropped as too long")


if __name__ == "__main__":
    main()
