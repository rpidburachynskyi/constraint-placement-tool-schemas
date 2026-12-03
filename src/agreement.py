"""Aggregate blind annotations (3 annotators) and compare them with the extractor and with the author's labels.

Input: annotation/annotations_raw[_<version>].json (the workflow result).
Output: results/annotation_agreement[_<version>].json.
Usage: .venv/bin/python -m src.agreement [v3]
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

from src.census import HERE
from src.stats import wilson


def fleiss_kappa(table: list[list[int]]) -> float:
    """table[i][j] = number of raters putting item i in category j; equal raters per item."""
    n = sum(table[0])
    N = len(table)
    k = len(table[0])
    p_j = [sum(row[j] for row in table) / (N * n) for j in range(k)]
    P_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in table]
    P_bar = sum(P_i) / N
    P_e = sum(p * p for p in p_j)
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else 1.0


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def _types(constraints) -> frozenset:
    return frozenset(c["type"] for c in constraints)


def main(version: str = "v2"):
    suffix = "" if version == "v2" else f"_{version}"
    raw = json.load(open(os.path.join(HERE, "annotation", f"annotations_raw{suffix}.json")))
    present = {job["file"] for job in raw}
    by = defaultdict(dict)  # (file) -> item -> annotator -> answer
    for job in raw:
        for it in job["items"]:
            # round 2 used annotators D, E, F; positions are what matters, so map them onto A, B, C
            slot = {"D": "A", "E": "B", "F": "C", "G": "A", "H": "B", "I": "C"}.get(job["annotator"], job["annotator"])
            by[job["file"]].setdefault(it["item"], {})[slot] = it
    out = {}
    # ---------- precision packets
    for f in ("packet_precision_v1final.jsonl", f"packet_precision_{version}.jsonl"):
        if f not in present:
            continue
        items = by[f]
        complete = {k: v for k, v in items.items() if len(v) == 3}
        table = [[sum(v[a]["correct"] for a in "ABC"), sum(not v[a]["correct"] for a in "ABC")] for v in complete.values()]
        majority = {k: sum(v[a]["correct"] for a in "ABC") >= 2 for k, v in complete.items()}
        unanimous = sum(1 for v in complete.values() if len({v[a]["correct"] for a in "ABC"}) == 1)
        k = sum(majority.values())
        res = {"items": len(items), "complete": len(complete), "majority_correct": k,
               "precision_majority": k / len(complete), "wilson95": wilson(k, len(complete)),
               "unanimous_items": unanimous, "fleiss_kappa": fleiss_kappa(table),
               "disagreements": {k2: {a: (v[a]["correct"], v[a]["reason"]) for a in "ABC"}
                                 for k2, v in complete.items() if len({v[a]["correct"] for a in "ABC"}) > 1},
               "majority_incorrect": {k2: [v[a]["reason"] for a in "ABC" if not v[a]["correct"]]
                                      for k2, v in complete.items() if not majority[k2]}}
        if f == "packet_precision_v1final.jsonl":
            author = json.load(open(os.path.join(HERE, "results", "precision_final_labels.json")))["labels"]
            amap = {f"F{l['i']:03d}": l["correct"] for l in author}
            keys = sorted(complete)
            res["author_vs_majority_cohen_kappa"] = cohen_kappa([amap[x] for x in keys], [majority[x] for x in keys])
            res["author_vs_majority_agree"] = sum(amap[x] == majority[x] for x in keys)
            res["author_vs_majority_diff"] = {x: {"author": amap[x], "majority": majority[x]} for x in keys if amap[x] != majority[x]}
        else:
            rows = {r["item"]: r for r in map(json.loads, open(os.path.join(HERE, "results", f"precision_{version}_sample.jsonl")))}
            for corpus in ("bfcl", "automatelab"):
                ks = [x for x in complete if rows[x]["corpus"] == corpus]
                kk = sum(majority[x] for x in ks)
                res[corpus] = {"k": kk, "n": len(ks), "wilson95": wilson(kk, len(ks))}
        out[f] = res
    # ---------- recall packet: type-level comparison with the extractor
    f = f"packet_recall_{version}.jsonl"
    rows = {r["item"]: r for r in map(json.loads, open(os.path.join(HERE, "results", f"recall_{version}_sample.jsonl")))}
    items = {k: v for k, v in by[f].items() if len(v) == 3}
    per_type_votes = {}
    missed = {}
    for it, v in items.items():
        votes = Counter(t for a in "ABC" for t in _types(v[a]["constraints"]))
        gold = {t for t, c in votes.items() if c >= 2}
        per_type_votes[it] = dict(votes)
        # the extractor proposed nothing for S2/S3 items by construction, so every gold type is a miss
        missed[it] = sorted(gold)
    sizes = {}
    est = {}
    for corpus in ("bfcl", "automatelab"):
        for s in ("S2", "S3"):
            ks = [x for x in items if rows[x]["corpus"] == corpus and rows[x]["stratum"] == s]
            sizes[(corpus, s)] = ks
    strata = json.load(open(os.path.join(HERE, "results", f"recall_{version}_strata.json")))
    pv2 = out[f"packet_precision_{version}.jsonl"]
    for corpus in ("bfcl", "automatelab"):
        s2 = sizes[(corpus, "S2")]
        s3 = sizes[(corpus, "S3")]
        r2 = sum(bool(missed[x]) for x in s2) / len(s2)
        r3 = sum(bool(missed[x]) for x in s3) / len(s3)
        tp = strata[corpus]["S1"] * pv2[corpus]["k"] / pv2[corpus]["n"]
        fn = strata[corpus]["S2"] * r2 + strata[corpus]["S3"] * r3
        est[corpus] = {"S2_missed": sum(bool(missed[x]) for x in s2), "S2_n": len(s2),
                       "S3_missed": sum(bool(missed[x]) for x in s3), "S3_n": len(s3),
                       "tp_est": tp, "fn_est": fn, "recall_est": tp / (tp + fn),
                       "missed_types": dict(Counter(t for x in s2 + s3 for t in missed[x]))}
    # agreement on "has any constraint" (binary)
    table = [[sum(bool(v[a]["constraints"]) for a in "ABC"), sum(not v[a]["constraints"] for a in "ABC")] for v in items.values()]
    out[f] = {"items": len(items), "fleiss_kappa_any_constraint": fleiss_kappa(table), "recall_estimate": est,
              "missed_items": {x: {"gold_types": missed[x], "votes": per_type_votes[x],
                                   "description": rows[x]["description"][:300],
                                   "constraints_A": items[x]["A"]["constraints"]} for x in items if missed[x]}}
    with open(os.path.join(HERE, "results", f"annotation_agreement{suffix}.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False, default=str)
    summary = {f: {k: v for k, v in r.items() if not isinstance(v, dict) or k in ("bfcl", "automatelab", "recall_estimate")} for f, r in out.items()}
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2")
