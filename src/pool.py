"""Manipulation pool: (BFCL task, function, parameter, constraint type) items whose ground truth uses the parameter.

An item is kept when
  * the constraint can be isolated (operators.build_conditions does not raise NotManipulable);
  * every ground-truth call of that function gives the parameter a value (for enum/format/range/required),
    or allows omitting it and lists the default (for default);
  * at least one ground-truth alternative of every such call satisfies the KW node, so that the constrained task stays
    answerable (otherwise the ground truth contradicts the documented contract and the item is excluded).
Every exclusion is counted by reason in results/pool_exclusions.json. Only top-level parameters are manipulated.

    python -m src.pool
"""

from __future__ import annotations

import collections
import json
import os

from jsonschema import Draft202012Validator

from src.bfcl_data import BFCL_VERSION, function_to_json_schema, load_all
from src.operators import NotManipulable, build_conditions
from src.repair import FORMAT_CHECKER

CTYPES = ["enum", "format", "range", "default", "required"]
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def _gt_values(entry: dict, func: str, param: str) -> list[list] | None:
    """Alternatives for `param` in every ground-truth call of `func`; None when `func` is not called."""
    calls = [c[func] for c in entry["ground_truth"] if func in c]
    if not calls:
        return None
    return [call.get(param, [""]) for call in calls]


def needs_conversion(entry: dict, gt: list[list]) -> bool:
    """True when no non-empty ground-truth value occurs literally (case-insensitively) in the user's messages:
    the model cannot copy the value and has to produce the constrained form itself."""
    text = " ".join(m.get("content") or "" for turn in entry["question"] for m in turn).lower()
    vals = [a for alts in gt for a in alts if a != "" and a is not None]
    def lit(a):
        return json.dumps(a) if isinstance(a, (list, dict, bool)) else str(a)
    return not any(lit(a).lower() in text for a in vals)


def _valid(node: dict, value) -> bool:
    return Draft202012Validator(node, format_checker=FORMAT_CHECKER).is_valid(value)


def build_pool() -> tuple[list[dict], collections.Counter]:
    items, excl = [], collections.Counter()
    for entry in load_all():
        for raw in entry["function"]:
            func = function_to_json_schema(raw)
            params = func["parameters"]
            required = set(params.get("required", []) or [])
            for name, node in (params.get("properties") or {}).items():
                for ctype in CTYPES:
                    try:
                        built = build_conditions(name, node, name in required, ctype)
                    except NotManipulable as e:
                        if str(e) != "no constraint of this type" and str(e) != "parameter is not required":
                            excl[f"{ctype}: {e}"] += 1
                        continue
                    gt = _gt_values(entry, raw["name"], name)
                    if gt is None:
                        excl[f"{ctype}: function not called in ground truth"] += 1
                        continue
                    if ctype == "default":
                        d = built["keywords"]["default"]
                        if d is None:
                            excl[f"{ctype}: default is null"] += 1
                            continue
                        if not all("" in alts and d in alts for alts in gt):
                            excl[f"{ctype}: ground truth does not accept omission and the default"] += 1
                            continue
                    else:
                        if any(alts == [""] for alts in gt):
                            excl[f"{ctype}: parameter not used in ground truth"] += 1
                            continue
                        if ctype != "required":
                            kw_node = built["conditions"]["KW"][0]
                            if not all(any(a != "" and _valid(kw_node, a) for a in alts) for alts in gt):
                                excl[f"{ctype}: no ground-truth value satisfies the constraint"] += 1
                                continue
                    items.append({
                        "id": f"{entry['id']}::{raw['name']}::{name}::{ctype}",
                        "task_id": entry["id"], "category": entry["category"], "function": raw["name"],
                        "param": name, "ctype": ctype, "source": built["source"],
                        "keywords": built["keywords"], "sentence": built["sentence"],
                        "n_functions": len(entry["function"]), "n_calls": len(gt),
                        "needs_conversion": needs_conversion(entry, gt),
                    })
    return items, excl


def main() -> None:
    items, excl = build_pool()
    with open(os.path.join(OUT, "pool.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    by = collections.Counter((it["ctype"], it["source"]) for it in items)
    summary = {
        "bfcl_version": BFCL_VERSION, "items": len(items),
        "tasks": len({it["task_id"] for it in items}),
        "by_ctype_source": {f"{c}/{s}": n for (c, s), n in sorted(by.items())},
        "by_category": dict(collections.Counter(it["category"] for it in items)),
        "exclusions": dict(excl.most_common()),
    }
    with open(os.path.join(OUT, "pool_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
