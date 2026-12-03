"""Proposals that the annotator majority marks as false (held-out sample of src/final_eval.py), for a blind manual review.

Uses the cached rewrites in cache/llmfix; no model is called.
    python src/false_proposals.py annotation/false_proposals_review.json
"""
import json, os, sys, collections
sys.path.insert(0, os.getcwd())
from src import final_eval as fe
rows = [json.loads(l) for l in open("results/final_sample.jsonl")]
raw = json.load(open("annotation/annotations_raw_final.json"))
gold, per_ann, _ = fe._gold(raw)
ann_detail = collections.defaultdict(dict)
for ch in raw:
    for it in ch["items"]:
        ann_detail[it["item"]][ch["annotator"]] = it["constraints"]
out = []
n_llm_status = collections.Counter()
for r in rows:
    node = dict(r["schema"], description=r["description"]); pname = r["param"].split(".")[-1]
    params = {"type": "object", "properties": {pname: node}}
    if r["required_in_schema"]: params["required"] = [pname]
    res = fe.rewrite(params, None)
    n_llm_status[res["status"]] += 1
    if res["params"] is None:
        llm_t, new = set(), None
    else:
        new = res["params"]["properties"][pname]
        req = pname in (res["params"].get("required") or [])
        llm_t = fe.added_types(node, new, r["required_in_schema"], req)
    det_t = {fe.KW_TYPES.get(k, k) for k in r["proposed"]}
    g = gold.get(r["item"], set())
    for sysname, p, prop in (("deterministic", det_t, r["proposed"]), ("llm", llm_t, new)):
        for t in sorted(p - g):
            out.append({"item": r["item"], "corpus": r["corpus"], "stratum": r["stratum"], "tool": r.get("tool"), "param": r["param"],
                        "schema": r["schema"], "description": r["description"], "system": sysname, "false_type": t,
                        "proposal": prop, "majority_types": sorted(g), "annotators": ann_detail[r["item"]]})
print(dict(n_llm_status), len(out), collections.Counter(o["system"] for o in out), collections.Counter((o["system"], o["false_type"]) for o in out))
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
