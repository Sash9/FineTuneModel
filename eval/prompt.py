"""The single prompt template and output parser used for every model.

Base small model, fine-tuned small model, and the teacher all receive exactly
these messages, and Phase 4 trains on them with the gold query as the
assistant turn. Wording is tuned on the dev set only, then frozen: the hash
of the template, conventions and parser rules is recorded in eval/FROZEN, and
tests fail if it drifts afterwards.
"""

from __future__ import annotations

import hashlib
import inspect
import re
from pathlib import Path

from verifier.schema import Schema

ROOT = Path(__file__).resolve().parents[1]
CONVENTIONS_PATH = ROOT / "data" / "questions" / "CONVENTIONS.md"
FROZEN_PATH = Path(__file__).resolve().parent / "FROZEN"

PROMPT_VERSION = "v2"

SYSTEM = (
    "You are an expert in Prometheus monitoring. You translate questions about a "
    "service's metrics into a single PromQL query."
)

USER_TEMPLATE = """\
{schema}

Conventions for interpreting the question:
{conventions}

Question: {question}

Reply with only the PromQL query, on a single line, with no explanation."""


def conventions_text(path: Path = CONVENTIONS_PATH) -> str:
    """The conventions table from CONVENTIONS.md as '- wording: default' lines."""
    rows = []
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 2 or cells[0] in ("Wording", "") or set(cells[0]) <= set("-"):
            continue
        rows.append(f"- {cells[0]}: {cells[1]}")
    if not rows:
        raise ValueError(f"no conventions found in {path}")
    return "\n".join(rows)


def build_messages(schema: Schema, question: str) -> list[dict[str, str]]:
    """Chat messages for one question: a system turn and a user turn."""
    user = USER_TEMPLATE.format(schema=schema.render(), conventions=conventions_text(), question=question)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Output parsing. Rules, applied in order:
# 1. If the output has a fenced code block, use the first block's contents,
#    joining its lines with spaces (a fenced block is one query).
# 2. Otherwise take the first non-empty line; if its brackets are unbalanced,
#    keep appending lines until they balance (an unfenced multi-line query).
# 3. Strip a leading label such as "PromQL:" or "Query:", wrapping backticks,
#    and a trailing semicolon; collapse whitespace.
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```[ \t]*[A-Za-z]*[ \t]*\n?(.*?)```", re.DOTALL)
_LABEL = re.compile(r"^(?:promql|query|answer)\s*:\s*", re.IGNORECASE)


def _balanced(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
    return depth <= 0


def parse_output(text: str) -> str:
    """The candidate query extracted from a model's raw output ('' if none)."""
    fenced = _FENCE.search(text)
    if fenced:
        query = " ".join(fenced.group(1).split())
    else:
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        if not lines:
            return ""
        query = lines[0]
        for nxt in lines[1:]:
            if _balanced(query):
                break
            query += " " + nxt
    query = _LABEL.sub("", query.strip())
    query = query.strip().strip("`").strip()
    query = query.removesuffix(";").strip()
    return " ".join(query.split())


def prompt_hash() -> str:
    """Hash of everything that defines the prompt and parser."""
    parts = [PROMPT_VERSION, SYSTEM, USER_TEMPLATE, conventions_text(),
             inspect.getsource(parse_output), _FENCE.pattern, _LABEL.pattern]
    return hashlib.sha256("\n\x00\n".join(parts).encode()).hexdigest()[:16]


def frozen_hash() -> str | None:
    """The hash recorded when the prompt was frozen, or None before freezing."""
    if not FROZEN_PATH.exists():
        return None
    return FROZEN_PATH.read_text().split()[0]
