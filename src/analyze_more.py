"""Descriptive breakdowns promised in prereg.md (no multiplicity correction) and the numbers behind the figures.

    python -m src.analyze_more   -> results/analysis_more.json

  by_source, by_category   KW-NONE, PROSE-NONE, KW-PROSE on the core items, per model
  keyword_kind             format items split by the keyword used (pattern vs format), per model; prereg asks for the
                           pattern items of gemini-2.5-flash-lite to be reported as "keyword not delivered"
  pooled                   per-item mean over the models, then an item bootstrap: the panel-level contrast
  failure_modes            how a response fails the primary outcome, per condition
  ast_gap                  responses BFCL's AST checker accepts although the value breaks the constraint
"""

from __future__ import annotations

import collections
import json
import os

from src.analyze import ROOT, bootstrap_diff, load, mcnemar_exact

MODELS = ["qwen3-14b", "gpt-5-nano", "gpt-5-mini", "claude-haiku-5.5", "gemini-2.5-flash-lite", "mistral-small-3.2",
          "gpt-oss-20b", "gemma-3-27b"]
CORE = {"format", "range", "enum"}
CONTRASTS = [("KW", "NONE"), ("PROSE", "NONE"), ("KW", "PROSE"), ("BOTH", "KW"), ("BOTH", "PROSE")]


def pool() -> dict:
    return {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results", "pool.jsonl"), encoding="utf-8")}


def tables(rows: list[dict]) -> dict:
    t = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if not r["error"]:
            t[r["cond"]][r["item"]].append(bool(r["primary"]))
    return t


def contrast(t: dict, its: list[str], a: str, b: str) -> dict | None:
    its = [i for i in its if i in t[a] and i in t[b]]
    if not its:
        return None
    avg = lambda c, i: sum(t[c][i]) / len(t[c][i])
    maj = lambda c, i: sum(t[c][i]) * 2 > len(t[c][i])
    bb = sum(1 for i in its if maj(a, i) and not maj(b, i))
    cc = sum(1 for i in its if not maj(a, i) and maj(b, i))
    est, lo, hi = bootstrap_diff([(avg(a, i), avg(b, i)) for i in its])
    return {"n": len(its), "rate_a": round(sum(avg(a, i) for i in its) / len(its), 8),
            "rate_b": round(sum(avg(b, i) for i in its) / len(its), 8), "diff": round(est, 8),
            "ci95": [round(lo, 8), round(hi, 8)], "a_only": bb, "b_only": cc, "p": mcnemar_exact(bb, cc, "two-sided")}


def main() -> dict:
    p = pool()
    core = [i for i, it in p.items() if i in set(json.load(open(os.path.join(ROOT, "results", "main_items_core.json"))))]
    kind = {i: ("pattern" if "pattern" in p[i]["keywords"] else "format") for i in core if p[i]["ctype"] == "format"}
    out = {"by_source": {}, "by_category": {}, "keyword_kind": {}, "pooled": {}, "failure_modes": {}, "ast_gap": {},
           "keyword_kind_counts": dict(collections.Counter(kind.values()))}
    per_item = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in MODELS:
        rows = [r for r in load(f"main_{m}") if r["ctype"] in CORE]
        t = tables(rows)
        for field, key in (("by_source", "source"), ("by_category", "category")):
            out[field][m] = {}
            for v in sorted({p[i][key] for i in core}):
                its = [i for i in core if p[i][key] == v]
                out[field][m][v] = {f"{a}-{b}": contrast(t, its, a, b) for a, b in CONTRASTS[:3]}
        out["keyword_kind"][m] = {k: {f"{a}-{b}": contrast(t, [i for i, v in kind.items() if v == k], a, b)
                                      for a, b in CONTRASTS} for k in ("pattern", "format")}
        for c in t:
            for i, v in t[c].items():
                per_item[c][i].append(sum(v) / len(v))
        modes, gap = collections.defaultdict(collections.Counter), {}
        for r in rows:
            if r["error"]:
                continue
            c = modes[r["cond"]]
            c["n"] += 1
            if r["primary"]:
                c["ok"] += 1
            elif not r["target_called"]:
                c["target_not_called"] += 1
            elif r.get("valid_given_present") is False:
                c["value_violates"] += 1
            else:
                c["omitted_where_required"] += 1
        for c, rs in collections.Counter(r["cond"] for r in rows if not r["error"]).items():
            sel = [r for r in rows if r["cond"] == c and not r["error"]]
            viol = [r for r in sel if r["target_called"] and r.get("valid_given_present") is False]
            gap[c] = {"responses": len(sel), "value_violates": len(viol),
                      "of_which_ast_accepts": sum(1 for r in viol if r.get("ast_valid"))}
        out["failure_modes"][m] = {c: dict(v) for c, v in modes.items()}
        out["ast_gap"][m] = gap
    full = [i for i in core if all(len(per_item[c][i]) == len(MODELS) for c in ("KW", "NONE", "PROSE", "BOTH"))]
    mean = lambda c, i: sum(per_item[c][i]) / len(per_item[c][i])
    out["pooled"]["n_items"] = len(full)
    out["pooled"]["rate"] = {c: round(sum(mean(c, i) for i in full) / len(full), 8) for c in ("KW", "PROSE", "BOTH", "NONE", "NATURAL")
                             if all(len(per_item[c][i]) == len(MODELS) for i in full)}
    groups = [("all", full)] + [(ct, [i for i in full if p[i]["ctype"] == ct]) for ct in sorted(CORE)]
    groups += [(f"format/{k}", [i for i in full if kind.get(i) == k]) for k in ("pattern", "format")]
    for sel, its in groups:
        out["pooled"][sel] = {"n": len(its), "rate": {c: round(sum(mean(c, i) for i in its) / len(its), 8)
                                                      for c in ("KW", "PROSE", "BOTH", "NONE")}}
        for a, b in CONTRASTS:
            est, lo, hi = bootstrap_diff([(mean(a, i), mean(b, i)) for i in its])
            out["pooled"][sel][f"{a}-{b}"] = {"diff": round(est, 8), "ci95": [round(lo, 8), round(hi, 8)]}
    # the same panel contrast without the model whose provider drops `pattern`
    gi = MODELS.index("gemini-2.5-flash-lite")
    wo = lambda c, i: (sum(per_item[c][i]) - per_item[c][i][gi]) / (len(MODELS) - 1)
    out["pooled"]["all_without_gemini"] = {}
    for a, b in CONTRASTS:
        est, lo, hi = bootstrap_diff([(wo(a, i), wo(b, i)) for i in full])
        out["pooled"]["all_without_gemini"][f"{a}-{b}"] = {"diff": round(est, 8), "ci95": [round(lo, 8), round(hi, 8)]}
    json.dump(out, open(os.path.join(ROOT, "results", "analysis_more.json"), "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    r = main()
    print("kinds", r["keyword_kind_counts"])
    print(json.dumps(r["pooled"], indent=0)[:1800])
    for m in MODELS:
        kk = r["keyword_kind"][m]
        print(m, {k: {c: (v[c]["rate_a"], v[c]["rate_b"], v[c]["diff"], v[c]["ci95"]) for c in ("KW-NONE", "KW-PROSE")} for k, v in kk.items()})
        print("   src", {s: {c: x[c]["diff"] for c in x} for s, x in r["by_source"][m].items()})
        print("   fail", r["failure_modes"][m].get("NONE"), r["failure_modes"][m].get("KW"))
        print("   gap", r["ast_gap"][m].get("NONE"), r["ast_gap"][m].get("KW"))
