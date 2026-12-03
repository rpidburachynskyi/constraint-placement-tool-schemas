"""Loading BFCL v4 single-turn categories and converting their schemas to standard JSON Schema.

BFCL stores parameters in a Gorilla dialect ("dict", "float", "tuple", "any"). The conversion follows
bfcl_eval.model_handler.utils._cast_to_openai_type with GORILLA_TO_OPENAPI (bfcl-eval 2026.3.23).
"""

from __future__ import annotations

import copy
import json
import os
from importlib.util import find_spec
from typing import Iterator

BFCL_VERSION = "2026.3.23"
DATA_DIR = os.path.join(os.path.dirname(find_spec("bfcl_eval").origin), "data")

# Python-language AST categories (Java/JS excluded: their checker converts string literals).
CATEGORIES = [
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
]

GORILLA_TO_JSONSCHEMA = {
    "integer": "integer", "number": "number", "float": "number", "string": "string",
    "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array",
    "dict": "object", "object": "object", "tuple": "array", "any": "string",
    "byte": "integer", "short": "integer", "long": "integer", "double": "number",
    "char": "string", "ArrayList": "array", "Array": "array", "HashMap": "object",
    "Hashtable": "object", "Queue": "array", "Stack": "array", "Any": "string",
    "String": "string", "Bigint": "integer",
}


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_category(category: str) -> list[dict]:
    """Return test entries of a category, each with its `ground_truth` attached."""
    entries = _read_jsonl(os.path.join(DATA_DIR, f"BFCL_v4_{category}.json"))
    answers = {
        a["id"]: a["ground_truth"]
        for a in _read_jsonl(os.path.join(DATA_DIR, "possible_answer", f"BFCL_v4_{category}.json"))
    }
    for e in entries:
        e["category"] = category
        e["ground_truth"] = answers[e["id"]]
    return entries


def load_all(categories: list[str] = CATEGORIES) -> list[dict]:
    return [e for c in categories for e in load_category(c)]


def to_json_schema(node: dict) -> dict:
    """Convert one Gorilla-dialect schema node (recursively) to JSON Schema."""
    node = copy.deepcopy(node)
    t = node.get("type")
    if isinstance(t, str) and t in GORILLA_TO_JSONSCHEMA:
        node["type"] = GORILLA_TO_JSONSCHEMA[t]
    if "properties" in node:
        node["properties"] = {k: to_json_schema(v) for k, v in node["properties"].items()}
    if isinstance(node.get("items"), dict):
        node["items"] = to_json_schema(node["items"])
    return node


def function_to_json_schema(func: dict) -> dict:
    """Return a copy of a BFCL function whose `parameters` is standard JSON Schema."""
    func = copy.deepcopy(func)
    params = to_json_schema(func["parameters"])
    params["type"] = "object"
    func["parameters"] = params
    return func


def iter_params(schema: dict, path: str = "") -> Iterator[tuple[str, dict, bool]]:
    """Yield (path, node, is_required) for every named property, descending into objects and array items."""
    required = set(schema.get("required", []) or [])
    for name, node in (schema.get("properties") or {}).items():
        p = f"{path}.{name}" if path else name
        yield p, node, name in required
        if isinstance(node, dict):
            if "properties" in node:
                yield from iter_params(node, p)
            items = node.get("items")
            if isinstance(items, dict) and "properties" in items:
                yield from iter_params(items, p + "[]")
