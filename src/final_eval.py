"""Held-out evaluation of the frozen extractor (v5) against an LLM rewriter, on one fresh blind sample.

Sampling: per corpus, S1 (extractor proposes something) 60, S2 (cue only) 40, S3 (nothing) 40, excluding every
parameter of every earlier sample. Annotators get ONE shuffled packet with task R (list the constraints yourself), so
they know neither the stratum nor any system's output. Both systems are scored against the annotator majority at
constraint-type level; the stratum weights turn sample counts into corpus-level estimates.

    python -m src.final_eval sample        -> results/final_sample.jsonl, annotation/packet_final.jsonl
    python -m src.final_eval score         -> results/final_eval.json   (needs annotation/annotations_raw_final.json)
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import os
import random
import sys

from src.bfcl_data import iter_params
from src.census import HERE, automatelab_tools, bfcl_tools, extracted_types, schema_has
from src.extract import extract
from src.llmfix import KW_TYPES, MODEL, added_types, rewrite
from src.stats import wilson

PREVIOUS = ["precision_dev_sample.jsonl", "precision_test_sample.jsonl", "precision_final_sample.jsonl",
            "recall_sample.jsonl"] + [f"{k}_{v}_sample.jsonl" for k in ("precision", "recall") for v in ("v2", "v3", "v4")]
SEED = 5001
QUOTA = {"S1": 60, "S2": 40, "S3": 40}


def _node_view(node: dict) -> dict:
    return {k: v for k, v in node.items() if k not in ("description", "properties")}


def sample() -> None:
    seen = set()
    for name in PREVIOUS:
        seen |= {(r["tool"], r["param"]) for r in map(json.loads, open(os.path.join(HERE, "results", name)))}
    rng = random.Random(SEED)
    rows, sizes = [], {}
    for corpus, gen in [("bfcl", bfcl_tools()), ("automatelab", automatelab_tools())]:
        strata = {"S1": [], "S2": [], "S3": []}
        for tid, schema in gen:
            for path, node, is_req in iter_params(schema):
                if not isinstance(node, dict) or not node.get("description") or (tid, path) in seen:
                    continue
                ex = extract(path.split(".")[-1], node, is_req)
                row = {"corpus": corpus, "tool": tid, "param": path, "required_in_schema": is_req,
                       "schema": _node_view(node), "description": node["description"],
                       "proposed": dict(ex.keywords, **({"required": True} if ex.required else {}))}
                if extracted_types(ex):
                    strata["S1"].append(row)
                elif {t for t in ex.cues if not schema_has(t, node, is_req)}:
                    strata["S2"].append(row)
                else:
                    strata["S3"].append(row)
        sizes[corpus] = {s: len(v) for s, v in strata.items()}
        for s, n in QUOTA.items():
            rows += [dict(r, stratum=s) for r in rng.sample(strata[s], n)]
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["item"] = f"F{i:03d}"
    with open(os.path.join(HERE, "results", "final_sample.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    json.dump(sizes, open(os.path.join(HERE, "results", "final_strata.json"), "w"), indent=1)
    with open(os.path.join(HERE, "annotation", "packet_final.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("item", "param", "required_in_schema", "schema", "description")},
                               ensure_ascii=False) + "\n")
    print(len(rows), sizes)


def _gold(raw: list) -> tuple[dict, dict, float]:
    votes = collections.defaultdict(collections.Counter)
    per_ann = collections.defaultdict(dict)
    for chunk in raw:
        for it in chunk["items"]:
            types = {c["type"] for c in it["constraints"]}
            per_ann[chunk["annotator"]][it["item"]] = types
            votes[it["item"]].update(types)
            votes[it["item"]]
    gold = {i: {t for t, n in c.items() if n >= 2} for i, c in votes.items()}
    # Fleiss kappa on "item has at least one constraint"
    anns = sorted(per_ann)
    items = sorted(gold)
    n = len(anns)
    P, p1 = [], 0
    for i in items:
        k = sum(1 for a in anns if per_ann[a].get(i))
        P.append((k * (k - 1) + (n - k) * (n - k - 1)) / (n * (n - 1)))
        p1 += k
    p1 /= len(items) * n
    pe = p1 ** 2 + (1 - p1) ** 2
    kappa = (sum(P) / len(P) - pe) / (1 - pe) if pe < 1 else 1.0
    return gold, per_ann, kappa


def score() -> dict:
    rows = [json.loads(l) for l in open(os.path.join(HERE, "results", "final_sample.jsonl"))]
    sizes = json.load(open(os.path.join(HERE, "results", "final_strata.json")))
    raw = json.load(open(os.path.join(HERE, "annotation", "annotations_raw_final.json")))
    gold, per_ann, kappa = _gold(raw)
    api_key = os.environ.get("OPENROUTER_API_KEY")

    def llm_types(r):
        node = dict(r["schema"], description=r["description"])
        params = {"type": "object", "properties": {r["param"].split(".")[-1]: node}}
        if r["required_in_schema"]:
            params["required"] = [r["param"].split(".")[-1]]
        res = rewrite(params, api_key)
        if res["params"] is None:
            return r["item"], set(), res["status"]
        new = res["params"]["properties"][r["param"].split(".")[-1]]
        req = r["param"].split(".")[-1] in (res["params"].get("required") or [])
        return r["item"], added_types(node, new, r["required_in_schema"], req), res["status"]

    with cf.ThreadPoolExecutor(12) as ex:
        llm = {i: (t, s) for i, t, s in ex.map(llm_types, rows)}
    det = {r["item"]: {KW_TYPES.get(k, k) for k in r["proposed"]} for r in rows}
    systems = {"deterministic v5": det, f"LLM rewriter ({MODEL})": {i: t for i, (t, _) in llm.items()}}
    rep = {"items": len(rows), "annotators": sorted(per_ann), "fleiss_kappa_any_constraint": round(kappa, 4),
           "llm_statuses": dict(collections.Counter(s for _, s in llm.values())), "systems": {}}
    for name, pred in systems.items():
        out = {}
        for corpus in ("bfcl", "automatelab"):
            tp = fp = fn = 0.0
            raw_counts = collections.Counter()
            by_type = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
            for r in rows:
                if r["corpus"] != corpus:
                    continue
                w = sizes[corpus][r["stratum"]] / QUOTA[r["stratum"]]
                g, p = gold.get(r["item"], set()), pred[r["item"]]
                tp += w * len(g & p); fp += w * len(p - g); fn += w * len(g - p)
                raw_counts.update({"tp": len(g & p), "fp": len(p - g), "fn": len(g - p)})
                for t in g | p:
                    by_type[t][0] += w * (t in g and t in p)
                    by_type[t][1] += w * (t in p and t not in g)
                    by_type[t][2] += w * (t in g and t not in p)
            out[corpus] = {
                "precision_est": round(tp / (tp + fp), 4) if tp + fp else None,
                "recall_est": round(tp / (tp + fn), 4) if tp + fn else None,
                "raw": dict(raw_counts),
                "by_type": {t: {"precision_est": round(a / (a + b), 4) if a + b else None,
                                "recall_est": round(a / (a + c), 4) if a + c else None} for t, (a, b, c) in by_type.items()},
            }
        # unweighted sample precision with Wilson interval (the S1 stratum carries the precision)
        tp_s = sum(len(gold.get(i, set()) & p) for i, p in pred.items())
        pp_s = sum(len(p) for p in pred.values())
        out["sample_precision"] = {"k": tp_s, "n": pp_s, "wilson95": [round(x, 4) for x in wilson(tp_s, pp_s)] if pp_s else None}
        rep["systems"][name] = out
    json.dump(rep, open(os.path.join(HERE, "results", "final_eval.json"), "w"), ensure_ascii=False, indent=1)
    return rep


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample()
    else:
        print(json.dumps(score(), ensure_ascii=False, indent=1))
