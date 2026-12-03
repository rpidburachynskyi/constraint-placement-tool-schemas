"""Inventory of value constraints in BFCL v4 schemas: schema keyword vs. description prose.

Prose cues are regular expressions, i.e. *candidates*; their precision is checked on a hand-labelled sample
(see notes/), so the counts below are upper bounds for "constraint only in the description".

Usage: .venv/bin/python -m src.inventory > results/inventory_bfcl.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict

from src.bfcl_data import CATEGORIES, BFCL_VERSION, function_to_json_schema, iter_params, load_all

KEYWORDS = {
    "enum": ("enum", "const"),
    "format": ("format", "pattern"),
    "range": ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
              "minLength", "maxLength", "minItems", "maxItems"),
    "default": ("default",),
}

PROSE = {
    "enum": re.compile(
        r"\b(one of|must be either|either ['\"]|possible values|valid values|allowed values|accepted values|"
        r"supported values|options (are|include)|choose from|can be ['\"])", re.I),
    "format": re.compile(
        r"(\bformat\b|\bformatted\b|YYYY|\bMM[-/]DD\b|\bHH:MM\b|\bISO[ -]?8601\b|\bin the form\b|\be\.g\., ?['\"])",
        re.I),
    "range": re.compile(
        r"\b(between -?\d|from -?\d[\d.]* to -?\d|range of|ranges from|at least \d|at most \d|minimum|maximum|"
        r"no more than|must not exceed|greater than|less than|non-negative|positive (integer|number))", re.I),
    "default": re.compile(r"\b(default|defaults|if not (specified|provided|given))\b", re.I),
    "required": re.compile(r"\b(required|mandatory|optional)\b", re.I),
}


def main() -> None:
    entries = load_all()
    seen_funcs: set[str] = set()
    per_cat = defaultdict(Counter)
    total = Counter()
    examples = defaultdict(list)
    for e in entries:
        for f in e["function"]:
            key = json.dumps(f, sort_keys=True)
            dup = key in seen_funcs
            seen_funcs.add(key)
            js = function_to_json_schema(f)
            for path, node, is_req in iter_params(js["parameters"]):
                desc = node.get("description", "") or ""
                c = per_cat[e["category"]]
                c["params"] += 1
                if not dup:
                    total["unique_params"] += 1
                c["required"] += is_req
                for t, kws in KEYWORDS.items():
                    in_schema = any(k in node for k in kws)
                    in_prose = bool(PROSE[t].search(desc))
                    c[f"{t}_schema"] += in_schema
                    c[f"{t}_prose"] += in_prose
                    c[f"{t}_prose_only"] += in_prose and not in_schema
                    c[f"{t}_both"] += in_prose and in_schema
                    if not dup:
                        total[f"{t}_schema"] += in_schema
                        total[f"{t}_prose_only"] += in_prose and not in_schema
                        total[f"{t}_both"] += in_prose and in_schema
                        if in_prose and not in_schema and len(examples[t]) < 15:
                            examples[t].append({"id": e["id"], "func": f["name"], "param": path, "desc": desc})
                req_cue = bool(PROSE["required"].search(desc))
                c["required_prose"] += req_cue
                if not dup:
                    total["required_schema"] += is_req
                    total["required_prose_cue"] += req_cue
    out = {
        "bfcl_eval_version": BFCL_VERSION,
        "categories": CATEGORIES,
        "entries": len(entries),
        "unique_functions": len(seen_funcs),
        "unique_function_totals": dict(total),
        "per_category": {k: dict(v) for k, v in per_cat.items()},
        "prose_only_examples": examples,
    }
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
