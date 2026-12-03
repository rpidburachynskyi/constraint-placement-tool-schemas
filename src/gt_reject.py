"""How often does a repaired schema reject the BFCL ground truth? Deterministic repairer vs LLM rewriter, same tasks.

For each task of the downstream repair items and each parameter of the target function: a parameter counts as
'blocked' when the repaired schema rejects EVERY non-empty ground-truth alternative that the original schema accepts.

    python -m src.gt_reject   -> results/gt_reject.json
"""

from __future__ import annotations

import json
import os

from jsonschema import Draft202012Validator

from src.bfcl_data import function_to_json_schema
from src.llmfix import fixed_params
from src.repair import FORMAT_CHECKER, repair
from src.run import entries

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _ok(node, v):
    return Draft202012Validator(node, format_checker=FORMAT_CHECKER).is_valid(v)


def main() -> dict:
    pool = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results", "pool.jsonl"))}
    ids = json.load(open(os.path.join(ROOT, "results", "repair_items.json")))
    seen, out = set(), {"deterministic": {"params": 0, "blocked": 0, "examples": []},
                        "llm": {"params": 0, "blocked": 0, "examples": [], "unusable_rewrites": 0}}
    for i in ids:
        it = pool[i]
        e = entries()[it["task_id"]]
        if (e["id"], it["function"]) in seen:
            continue
        seen.add((e["id"], it["function"]))
        raw = next(f for f in e["function"] if f["name"] == it["function"])
        orig = function_to_json_schema(raw)["parameters"]
        det, _ = repair(orig)
        llm = fixed_params(orig)
        if llm is None:
            out["llm"]["unusable_rewrites"] += 1
        for g in e["ground_truth"]:
            if it["function"] not in g:
                continue
            for p, alts in g[it["function"]].items():
                o_node = (orig.get("properties") or {}).get(p)
                if o_node is None:
                    continue
                vals = [a for a in alts if a != "" and _ok(o_node, a)]
                if not vals:
                    continue
                for name, sch in (("deterministic", det), ("llm", llm)):
                    if sch is None:
                        continue
                    node = (sch.get("properties") or {}).get(p, o_node)
                    out[name]["params"] += 1
                    if not any(_ok(node, a) for a in vals):
                        out[name]["blocked"] += 1
                        if len(out[name]["examples"]) < 12:
                            out[name]["examples"].append({"task": e["id"], "param": p, "gt": vals[:3],
                                                          "added": {k: v for k, v in node.items() if k not in o_node}})
    json.dump(out, open(os.path.join(ROOT, "results", "gt_reject.json"), "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    r = main()
    for k, v in r.items():
        print(k, v["params"], "blocked", v["blocked"], v.get("unusable_rewrites", ""))
        for x in v["examples"][:6]:
            print("   ", json.dumps(x, ensure_ascii=False)[:230])
