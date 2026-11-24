"""The teacher prompt for generating training examples."""

from __future__ import annotations

from eval.prompt import conventions_text
from generate.taxonomy import Pattern, RequestSpec
from verifier.schema import Schema

SYSTEM = (
    "You write training data for a small model that translates monitoring questions into PromQL. "
    "Every example must be correct, natural, and answerable from the given schema alone."
)

# Stable per schema (cached): schema, conventions and rules.
SHARED_TEMPLATE = """\
{schema}

Conventions (the query must follow these when interpreting a question):
{conventions}

Rules for every example:
- Use only metrics, labels and label values that appear in the schema, spelled exactly as written (including le values like "1.0").
- Vary the metrics, label filters, grouping, windows (from 1m up to 2h) and numbers across examples. Keep any offset at 1h or less.
- The query must be exactly what the conventions imply for the wording of the question; if a question is ambiguous, reword it until it isn't.
- Questions are plain language. Don't put PromQL syntax in them, and don't explain the query.
- Write each query on one line."""

# Varies per request.
TASK_TEMPLATE = """\
Pattern to practise: {pattern}

Write {n} different examples of this pattern for the service above. Each example is a question and the single PromQL query that answers it. Where it fits the pattern, build on these metrics: {focus}; use other metrics in the schema when they fit better.

Phrasing style for each example, in order:
{styles}"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "examples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"question": {"type": "string"}, "query": {"type": "string"}},
                "required": ["question", "query"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["examples"],
    "additionalProperties": False,
}


def build_request(spec: RequestSpec, schema: Schema, pattern: Pattern, styles: dict[str, str]) -> tuple[str, list[dict]]:
    """(system, messages) for one generation request. The first user block is the cache breakpoint."""
    style_lines = "\n".join(f"{i}. {s}: {styles[s]}" for i, s in enumerate(spec.styles, 1))
    shared = SHARED_TEMPLATE.format(schema=schema.render(), conventions=conventions_text())
    task = TASK_TEMPLATE.format(pattern=pattern.description, n=len(spec.styles), focus=", ".join(spec.focus),
                                styles=style_lines)
    content = [{"type": "text", "text": shared, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
               {"type": "text", "text": task}]
    return SYSTEM, [{"role": "user", "content": content}]
