"""Deterministic schema repairer: moves constraints stated in parameter descriptions into JSON Schema keywords.

No model is called. Descriptions are left unchanged (the prose stays; the keyword is added next to it), so the
repaired schema carries the same documented contract in a machine-checkable form.

Every proposed keyword passes two local gates before it is kept:
1. the repaired schema is valid JSON Schema (Draft 2020-12 meta-schema);
2. an extracted `default` satisfies the repaired parameter schema (type, enum, range, format).
The evaluation-only check against BFCL ground truth lives in src/check_repair.py; the repairer never sees it.
"""

from __future__ import annotations

import copy

from jsonschema import Draft202012Validator, FormatChecker

from src.extract import extract

FORMAT_CHECKER = FormatChecker()


def _apply(node: dict, keywords: dict) -> dict:
    node = copy.deepcopy(node)
    for k, v in keywords.items():
        if k.startswith("items."):
            items = node.setdefault("items", {"type": "string"})
            if isinstance(items, dict):
                items[k.split(".", 1)[1]] = v
        else:
            node[k] = v
    return node


def _default_ok(node: dict) -> bool:
    if "default" not in node:
        return True
    sub = {k: v for k, v in node.items() if k not in ("default", "description")}
    return Draft202012Validator(sub, format_checker=FORMAT_CHECKER).is_valid(node["default"])


def repair_object(schema: dict, log: list, path: str = "") -> dict:
    schema = copy.deepcopy(schema)
    required = list(schema.get("required", []) or [])
    props = schema.get("properties") or {}
    for name, node in list(props.items()):
        if not isinstance(node, dict):
            continue
        p = f"{path}.{name}" if path else name
        ex = extract(name, node, name in required)
        new = _apply(node, ex.keywords)
        if ex.keywords and not _default_ok(new):
            # keep every keyword except the conflicting default
            kw = {k: v for k, v in ex.keywords.items() if k != "default"}
            new = _apply(node, kw)
            log.append({"param": p, "dropped": "default", "reason": "default violates extracted constraints"})
            ex.keywords = kw
        if "properties" in new:
            new = repair_object(new, log, p)
        if isinstance(new.get("items"), dict) and "properties" in new["items"]:
            new["items"] = repair_object(new["items"], log, p + "[]")
        props[name] = new
        if ex.keywords:
            log.append({"param": p, "added": ex.keywords, "spans": ex.spans})
        if ex.required and name not in required:
            required.append(name)
            log.append({"param": p, "added": {"required": True}, "spans": {"required": ex.spans.get("required")}})
    if props:
        schema["properties"] = props
    if required:
        schema["required"] = required
    return schema


def repair(parameters: dict) -> tuple[dict, list]:
    """Return (repaired parameters schema, change log)."""
    log: list = []
    fixed = repair_object(parameters, log)
    Draft202012Validator.check_schema(fixed)
    return fixed, log
