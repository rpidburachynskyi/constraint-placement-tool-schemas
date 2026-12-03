"""Evaluation of the repairer on BFCL: does every repaired schema still accept every ground-truth value?

For each BFCL entry and each ground-truth call, every acceptable value of every parameter (BFCL lists the
alternatives; "" means "may be omitted") is validated against the parameter's original and repaired subschema.
Values the *original* schema already rejects are excluded (BFCL type quirks), and reported separately.

Usage: .venv/bin/python -m src.check_repair
"""

from __future__ import annotations

import json
import os
from collections import Counter

from jsonschema import Draft202012Validator

from src.bfcl_data import function_to_json_schema, load_all
from src.repair import FORMAT_CHECKER, repair

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _valid(sub: dict, value) -> bool:
    sub = {k: v for k, v in sub.items() if k != "description"}
    return Draft202012Validator(sub, format_checker=FORMAT_CHECKER).is_valid(value)


def main():
    c = Counter()
    rejections = []
    for e in load_all():
        funcs = {f["name"]: function_to_json_schema(f)["parameters"] for f in e["function"]}
        repaired = {n: repair(p) for n, p in funcs.items()}
        for call in e["ground_truth"]:
            for fname, args in call.items():
                if fname not in funcs:
                    continue
                orig, (fixed, log) = funcs[fname], repaired[fname]
                changed = {x["param"] for x in log if "added" in x}
                for pname, alternatives in args.items():
                    o_sub = orig.get("properties", {}).get(pname)
                    r_sub = fixed.get("properties", {}).get(pname)
                    if o_sub is None:
                        continue
                    present = [v for v in alternatives if v != ""]
                    if "" in alternatives and pname in fixed.get("required", []) and pname not in orig.get("required", []):
                        c["required_added_but_gt_allows_omission"] += 1
                        rejections.append({"id": e["id"], "func": fname, "param": pname, "kind": "required"})
                    ok_orig = [v for v in present if _valid(o_sub, v)]
                    if ok_orig and pname in changed:
                        c["gt_params_on_repaired"] += 1
                        if not any(_valid(r_sub, v) for v in ok_orig):
                            c["gt_params_all_alternatives_rejected"] += 1
                            rejections.append({"id": e["id"], "func": fname, "param": pname, "kind": "all_rejected",
                                               "values": ok_orig, "description": o_sub.get("description")})
                    for v in present:
                        if not _valid(o_sub, v):
                            c["gt_values_rejected_by_original"] += 1
                            continue
                        c["gt_values_checked"] += 1
                        if pname in changed:
                            c["gt_values_on_repaired_params"] += 1
                        if not _valid(r_sub, v):
                            c["gt_values_rejected_by_repaired"] += 1
                            rejections.append({"id": e["id"], "func": fname, "param": pname, "value": v,
                                               "added": [x["added"] for x in log if x.get("param") == pname and "added" in x],
                                               "description": o_sub.get("description")})
    out = {"counts": dict(c), "rejections": rejections}
    with open(os.path.join(HERE, "results", "repair_gt_check.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out["counts"], indent=1))
    for r in rejections[:40]:
        print(json.dumps(r, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
