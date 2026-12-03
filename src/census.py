"""Census of constraint placement: schema keyword / extractable from prose only / vague prose cue / none.

Corpora: BFCL v4 (Python AST categories, unique functions) and automatelab/mcp-servers-tool-catalog
(revision pinned in AUTOMATELAB_REV). Writes results/census.json. Precision/recall samples are drawn by src/eval_samples.py.

Usage: .venv/bin/python -m src.census
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter

from src.bfcl_data import BFCL_VERSION, function_to_json_schema, iter_params, load_all
from src.extract import extract, has_kw

AUTOMATELAB_REV = "52ae348f457b087b63f02c0efdf3cfb12257d8fb"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["enum", "format", "range", "default", "required"]
RANGE_KW = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "minItems", "maxItems")


def schema_has(t: str, node: dict, is_req: bool) -> bool:
    """Is a constraint of type t already encoded (on the node or inside its anyOf/oneOf/allOf branches)?"""
    if t == "enum":
        return has_kw(node, "enum", "const") or (isinstance(node.get("items"), dict) and "enum" in node["items"])
    if t == "format":
        return has_kw(node, "format", "pattern")
    if t == "range":
        return has_kw(node, *RANGE_KW)
    if t == "default":
        return has_kw(node, "default")
    return is_req


def extracted_types(ex) -> set[str]:
    out = set()
    for k in ex.keywords:
        if k in ("enum", "items.enum"):
            out.add("enum")
        elif k in ("format", "pattern"):
            out.add("format")
        elif k in RANGE_KW or k.removeprefix("items.") in RANGE_KW:
            out.add("range")
        elif k == "default":
            out.add("default")
    if ex.required:
        out.add("required")
    return out


def bfcl_tools():
    seen = set()
    for e in load_all():
        for f in e["function"]:
            key = json.dumps(f, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            yield f"bfcl:{e['id']}:{f['name']}", function_to_json_schema(f)["parameters"]


def automatelab_tools():
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(HERE, "cache", "automatelab", "tools.parquet")).to_pylist()
    seen = set()
    for r in t:
        key = (r["server_name"], r["tool_name"], r["input_schema"])
        if key in seen:
            continue
        seen.add(key)
        try:
            schema = json.loads(r["input_schema"] or "{}")
        except json.JSONDecodeError:
            continue
        yield f"al:{r['server_name']}:{r['tool_name']}", schema


def census(tools):
    c = Counter()
    rows = []
    for tid, schema in tools:
        c["tools"] += 1
        tool_flags = Counter()
        for path, node, is_req in iter_params(schema):
            if not isinstance(node, dict):
                continue
            c["params"] += 1
            c["params_with_description"] += bool(node.get("description"))
            ex = extract(path.split(".")[-1], node, is_req)
            got = extracted_types(ex)
            for t in TYPES:
                if schema_has(t, node, is_req):
                    c[f"{t}:schema"] += 1
                elif t in got:
                    c[f"{t}:prose_extractable"] += 1
                    tool_flags[t] += 1
                elif t in ex.cues:
                    c[f"{t}:prose_cue_only"] += 1
            if got:
                c["params_with_any_extractable"] += 1
                rows.append({"tool": tid, "param": path, "type": node.get("type"),
                             "description": node.get("description"), "keywords": ex.keywords,
                             "required_from_prose": ex.required, "spans": ex.spans})
            if ex.optional_conflict:
                c["optional_in_prose_but_required"] += 1
        if tool_flags:
            c["tools_with_any_extractable"] += 1
    return c, rows


def main():
    out = {"bfcl_eval_version": BFCL_VERSION, "automatelab_revision": AUTOMATELAB_REV}
    for name, gen in [("bfcl", bfcl_tools()), ("automatelab", automatelab_tools())]:
        c, _ = census(gen)
        out[name] = dict(sorted(c.items()))
    with open(os.path.join(HERE, "results", "census.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
