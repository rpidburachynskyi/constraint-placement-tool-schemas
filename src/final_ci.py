"""Intervals and a value-level score for the held-out evaluation of src/final_eval.py. No model is called: the rewrites
come from cache/llmfix.

    python -m src.final_ci  -> results/final_ci.json

Type level repeats final_eval: a proposal counts if the annotator majority names the same constraint type.
Value level is stricter: keyword and value must both agree with at least two annotators. Enum lists are compared as
sets; `format` and `pattern` are compared by the strings they accept from a fixed bank of dates, times and identifiers,
so that two regular expressions for the same form count as one. The intervals come from a bootstrap within strata
(10,000 resamples, seed 2026).
"""

from __future__ import annotations

import collections
import json
import os
import random
import re

from jsonschema import Draft202012Validator

from src.census import HERE
from src.final_eval import QUOTA, _gold
from src.llmfix import KW_TYPES, added_types, rewrite
from src.repair import FORMAT_CHECKER
from src.extract import extract  # noqa: F401  keeps the import order of final_eval
from src.stats import wilson

BANK = ["2024-12-11", "12/11/2024", "12-11-2024", "2024/12/11", "20241231", "2024-12", "12/2024",
        "23:59", "23:59:59", "11:59 PM", "2024-12-31T23:59:59Z", "2024-12-31T23:59:59", "2024-12-31T23:59:59+02:00",
        "2024-12-31 23:59:59", "2024-12-31 23:59", "a@b.co", "550e8400-e29b-41d4-a716-446655440000", "https://a.co/b", "abc", "123"]
N = 10000


def form_of(node: dict) -> str | None:
    try:
        v = Draft202012Validator({"type": "string", **node}, format_checker=FORMAT_CHECKER)
        ok = tuple(s for s in BANK if v.is_valid(s))
    except Exception:  # noqa: BLE001  an invalid regular expression stays an exact string
        return None
    return "form:" + "|".join(ok) if ok else None


def canon(keyword: str, value) -> tuple:
    if keyword in ("format", "pattern"):
        return ("form", form_of({keyword: value}) or f"{keyword}:{value}")
    if keyword in ("enum", "items.enum"):
        return ("enum", json.dumps(sorted(map(str, value))))
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return (keyword, json.dumps(value, sort_keys=True))


def gold_values(raw: list) -> dict:
    votes = collections.defaultdict(collections.Counter)
    for chunk in raw:
        for it in chunk["items"]:
            votes[it["item"]].update({canon(c["keyword"], c.get("value")) for c in it["constraints"] if c["type"] != "required"}
                                     | {("required", "true") for c in it["constraints"] if c["type"] == "required"})
    return {i: {k for k, n in c.items() if n >= 2} for i, c in votes.items()}


def added_values(old: dict, new: dict, req_before: bool, req_after: bool) -> set:
    out = set()
    for k in KW_TYPES:
        if k.startswith("items."):
            sub = k.split(".", 1)[1]
            o = (old.get("items") or {}).get(sub) if isinstance(old.get("items"), dict) else None
            n = (new.get("items") or {}).get(sub) if isinstance(new.get("items"), dict) else None
        else:
            o, n = old.get(k), new.get(k)
        if n is not None and o is None:
            out.add(canon(k, n))
    if req_after and not req_before:
        out.add(("required", "true"))
    return out


def estimate(rows: list, gold: dict, pred: dict, sizes: dict, corpus: str) -> tuple:
    tp = fp = fn = 0.0
    for r in rows:
        if r["corpus"] != corpus:
            continue
        w = sizes[corpus][r["stratum"]] / QUOTA[r["stratum"]]
        g, p = gold.get(r["item"], set()), pred[r["item"]]
        tp += w * len(g & p)
        fp += w * len(p - g)
        fn += w * len(g - p)
    return (tp / (tp + fp) if tp + fp else None), (tp / (tp + fn) if tp + fn else None)


def boot(rows: list, gold: dict, pred: dict, sizes: dict, corpus: str, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for r in rows:
        if r["corpus"] == corpus:
            strata[r["stratum"]].append(r)
    ps, rs = [], []
    for _ in range(N):
        tp = fp = fn = 0.0
        for s, rr in strata.items():
            w = sizes[corpus][s] / QUOTA[s]
            for r in rng.choices(rr, k=len(rr)):
                g, p = gold.get(r["item"], set()), pred[r["item"]]
                tp += w * len(g & p)
                fp += w * len(p - g)
                fn += w * len(g - p)
        if tp + fp:
            ps.append(tp / (tp + fp))
        if tp + fn:
            rs.append(tp / (tp + fn))
    q = lambda v: [sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v)) - 1]]
    p0, r0 = estimate(rows, gold, pred, sizes, corpus)
    return {"precision": p0, "precision_ci95": q(ps), "recall": r0, "recall_ci95": q(rs)}


def main() -> dict:
    rows = [json.loads(l) for l in open(os.path.join(HERE, "results", "final_sample.jsonl"))]
    sizes = json.load(open(os.path.join(HERE, "results", "final_strata.json")))
    raw = json.load(open(os.path.join(HERE, "annotation", "annotations_raw_final.json")))
    gold_t, per_ann, _ = _gold(raw)
    gold_v = gold_values(raw)
    types_det, vals_det, types_llm, vals_llm = {}, {}, {}, {}
    for r in rows:
        types_det[r["item"]] = {KW_TYPES.get(k, k) for k in r["proposed"]}
        vals_det[r["item"]] = {("required", "true") if k == "required" else canon(k, v) for k, v in r["proposed"].items()}
        name = r["param"].split(".")[-1]
        node = dict(r["schema"], description=r["description"])
        params = {"type": "object", "properties": {name: node}}
        if r["required_in_schema"]:
            params["required"] = [name]
        res = rewrite(params, None)
        if res["params"] is None:
            types_llm[r["item"]], vals_llm[r["item"]] = set(), set()
            continue
        new = res["params"]["properties"][name]
        req = name in (res["params"].get("required") or [])
        types_llm[r["item"]] = added_types(node, new, r["required_in_schema"], req)
        vals_llm[r["item"]] = added_values(node, new, r["required_in_schema"], req)
    # how often each pair of annotators gives the same set of types, the level at which the systems are scored
    anns = sorted(per_ann)
    same = [sum(per_ann[a].get(r["item"], set()) == per_ann[b].get(r["item"], set()) for r in rows) / len(rows)
            for i, a in enumerate(anns) for b in anns[i + 1:]]
    all3 = sum(len({frozenset(per_ann[a].get(r["item"], set())) for a in anns}) == 1 for r in rows)
    out = {"annotator_type_set_agreement": {"pairwise_mean": sum(same) / len(same), "all_three": all3, "items": len(rows)}, "systems": {}}
    for name, t, v in (("deterministic", types_det, vals_det), ("llm", types_llm, vals_llm)):
        o = {}
        for level, gold, pred in (("type", gold_t, t), ("value", gold_v, v)):
            tp = sum(len(gold.get(i, set()) & p) for i, p in pred.items())
            n = sum(len(p) for p in pred.values())
            o[level] = {"sample": {"k": tp, "n": n, "wilson95": list(wilson(tp, n))},
                        "bfcl": boot(rows, gold, pred, sizes, "bfcl"), "automatelab": boot(rows, gold, pred, sizes, "automatelab")}
        o["wrong_value_same_type"] = [{"item": r["item"], "proposed": sorted(map(str, v[r["item"] ] - gold_v.get(r["item"], set())))}
                                      for r in rows if (t[r["item"]] & gold_t.get(r["item"], set())) and (v[r["item"]] - gold_v.get(r["item"], set()))][:40]
        out["systems"][name] = o
    json.dump(out, open(os.path.join(HERE, "results", "final_ci.json"), "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    r = main()
    for k, x in r["systems"].items():
        for l in ("type", "value"):
            y = x[l]
            print(k, l, y["sample"]["k"], y["sample"]["n"], [round(v, 3) for v in y["sample"]["wilson95"]],
                  {c: {a: (round(b, 3) if isinstance(b, float) else [round(v, 3) for v in b]) for a, b in y[c].items()} for c in ("bfcl", "automatelab")})
    print(r["annotator_type_set_agreement"])
    for k, x in r["systems"].items():
        print(k, len(x["wrong_value_same_type"]))
        for w in x["wrong_value_same_type"][:14]:
            print("  ", w)
