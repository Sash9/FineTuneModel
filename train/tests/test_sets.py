"""Training sets: sizes, nesting, decontamination, prompt identity, and loss masking."""

import importlib.util
import json

import pytest

from eval.prompt import build_messages, parse_output
from train.make_sets import OUT, SIZE_A, build_sets, to_chat
from verifier.schema import load_all
from verifier.split import HELDOUT_SCHEMAS, TEST_PATH, load_jsonl

SETS = build_sets()
SCHEMAS = load_all()


def test_sizes_and_nesting():
    assert len(SETS["A"]) == SIZE_A
    assert len(SETS["C"]) == len(SETS["B"])
    assert {r["id"] for r in SETS["A"]} <= {r["id"] for r in SETS["B"]}


def test_no_test_skeletons_or_heldout_schemas():
    test_sk = {r["skeleton_hash"] for r in load_jsonl(TEST_PATH)}
    for rows in SETS.values():
        assert not any(r["skeleton_hash"] in test_sk for r in rows)
        assert not any(r["schema"] in HELDOUT_SCHEMAS for r in rows)


def test_files_match_manifest():
    import hashlib

    manifest = json.loads((OUT / "manifest.json").read_text())
    for name, info in manifest["sets"].items():
        data = (OUT / f"train_{name}.jsonl").read_bytes()
        assert hashlib.sha256(data).hexdigest() == info["sha256"], f"regenerate: python -m train.make_sets ({name})"


def test_chat_rows_use_eval_prompt_and_parse_back():
    for row in SETS["B"][:50]:
        chat = to_chat(row, SCHEMAS)
        assert chat["messages"][:2] == build_messages(SCHEMAS[row["schema"]], row["question"])
        assert parse_output(chat["messages"][2]["content"]) == row["query"]


@pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="needs the 'local' extra")
def test_loss_mask_covers_exactly_the_completion():
    from transformers import AutoTokenizer

    from train.train_lora import encode

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    except OSError:
        pytest.skip("tokenizer not downloadable")
    chat = to_chat(SETS["B"][0], SCHEMAS)
    enc = encode(tok, chat["messages"], 1024)
    learned = [t for t, l in zip(enc["input_ids"], enc["labels"]) if l != -100]
    assert tok.decode(learned) == chat["messages"][2]["content"] + "<|im_end|>\n"
    # The masked prompt is exactly what the eval runner feeds the model.
    prompt = tok.apply_chat_template(chat["messages"][:2], add_generation_prompt=True, tokenize=False)
    masked = [t for t, l in zip(enc["input_ids"], enc["labels"]) if l == -100]
    assert tok.decode(masked) == prompt


@pytest.mark.parametrize("kind", ["colab", "kaggle"])
def test_training_notebook_embeds_current_script(kind):
    from train.make_notebook import KAGGLE_NOTEBOOK, NOTEBOOK, SOURCE, build, build_kaggle

    nb, path = (build(), NOTEBOOK) if kind == "colab" else (build_kaggle(), KAGGLE_NOTEBOOK)
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert any(c == ("%%writefile train_lora.py\n" + SOURCE.read_text()).strip("\n") for c in code)
    assert json.loads(path.read_text()) == json.loads(json.dumps(nb)), "rebuild: python -m train.make_notebook"
