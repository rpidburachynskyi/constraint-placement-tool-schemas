"""H5 (strict vs plain on the same strict-form schema) and stage 6 (NATURAL vs REPAIRED vs LLMFIX, paired by item).

Reuses the tests of src/analyze.py. Item outcome: majority of 3 reps; difference: rep-averaged means, item bootstrap.
Holm-Bonferroni over the H5 family here; stage 6 was added after the pre-registration and is reported as exploratory.

    python -m src.analyze_extra   -> results/analysis_extra.json
"""

from __future__ import annotations

import collections
import json
import os

from src.analyze import bootstrap_diff, holm, mcnemar_exact

ROOT = os.path.join(os.path.dirname(__file__), "..")


def rows(run: str) -> list[dict]:
    return [json.loads(l) for l in open(os.path.join(ROOT, "results", f"scores_{run}.jsonl"), encoding="utf-8")]


def table(rs: list[dict], cond: str, field: str = "primary") -> dict:
    t = collections.defaultdict(list)
    for r in rs:
        if r["cond"] == cond and not r["error"] and r.get(field) is not None:
            t[r["item"]].append(bool(r[field]))
    return t


def compare(a: dict, b: dict, alternative: str) -> dict:
    its = sorted(set(a) & set(b))
    maj = lambda t, i: sum(t[i]) * 2 > len(t[i])
    avg = lambda t, i: sum(t[i]) / len(t[i])
    bb = sum(1 for i in its if maj(a, i) and not maj(b, i))
    cc = sum(1 for i in its if not maj(a, i) and maj(b, i))
    est, lo, hi = bootstrap_diff([(avg(a, i), avg(b, i)) for i in its])
    return {"n_items": len(its), "rate_a": round(sum(avg(a, i) for i in its) / len(its), 8),
            "rate_b": round(sum(avg(b, i) for i in its) / len(its), 8), "a_only": bb, "b_only": cc,
            "p": mcnemar_exact(bb, cc, alternative), "diff": round(est, 8), "ci95": [round(lo, 8), round(hi, 8)]}


def main() -> dict:
    out = {"h5": {}, "repair": {}, "strict_rejected": {}}
    pvals = {}
    for m in ("gpt-5-nano", "gpt-5-mini"):
        s, p = rows(f"strict_{m}"), rows(f"strictTplain_{m}")
        for cond in ("KW", "NONE"):
            c = compare(table(s, cond), table(p, cond), "greater" if cond == "KW" else "two-sided")
            c["valid_given_present"] = compare(table(s, cond, "valid_given_present"), table(p, cond, "valid_given_present"), "two-sided")
            out["h5"][f"{m}/{cond}"] = c
            if cond == "KW":
                pvals[f"{m}/{cond}"] = c["p"]
        err = {r["item"] for r in s if r["error"]}
        out["strict_rejected"][m] = {"items_rejected": len(err), "items_total": len({r["item"] for r in s})}
    for k, v in holm(pvals).items():
        out["h5"][k]["p_holm"] = v
    for m in ("qwen3-14b", "gpt-5-nano", "claude-haiku-5.5", "mistral-small-3.2"):
        rep, main_rows = rows(f"repair_{m}"), rows(f"main_{m}")
        ids = {r["item"] for r in rep}
        nat = table([r for r in main_rows if r["item"] in ids], "NATURAL")
        res = {}
        for ct, types in (("all", None), ("format+range+enum", {"format", "range", "enum"}), ("default", {"default"})):
            keep = {r["item"] for r in rep if types is None or r["ctype"] in types}
            sub = lambda t: {i: v for i, v in t.items() if i in keep}
            res[ct] = {"REPAIRED-NATURAL": compare(sub(table(rep, "REPAIRED")), sub(nat), "two-sided"),
                       "LLMFIX-NATURAL": compare(sub(table(rep, "LLMFIX")), sub(nat), "two-sided"),
                       "REPAIRED-LLMFIX": compare(sub(table(rep, "REPAIRED")), sub(table(rep, "LLMFIX")), "two-sided")}
        # violations a validator can now catch: NATURAL answers that break the constraint while giving a value
        viol = [r for r in main_rows if r["item"] in ids and r["cond"] == "NATURAL" and not r["error"]
                and r["ctype"] in ("format", "range", "enum") and r.get("valid_given_present") is False]
        res["natural_violations_catchable"] = {"responses": len(viol), "items": len({r["item"] for r in viol}),
            "of_responses": sum(1 for r in main_rows if r["item"] in ids and r["cond"] == "NATURAL" and not r["error"]
                                and r["ctype"] in ("format", "range", "enum"))}
        out["repair"][m] = res
    s = rows("strictnat_gpt-5-nano")
    out["strict_only_baseline_nano"] = {"REPAIRED-NATURAL under strict": compare(table(s, "REPAIRED"), table(s, "NATURAL"), "two-sided")}
    json.dump(out, open(os.path.join(ROOT, "results", "analysis_extra.json"), "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    r = main()
    for k, v in r["h5"].items():
        g = v["valid_given_present"]
        print("H5", k, f"strict {v['rate_a']} plain {v['rate_b']} diff {v['diff']} {v['ci95']} b/c {v['a_only']}/{v['b_only']} p={v['p']:.3g} holm={v.get('p_holm','-')} n={v['n_items']} | valid|present {g['rate_a']} vs {g['rate_b']}")
    print(r["strict_rejected"])
    for m, res in r["repair"].items():
        for ct in ("all", "format+range+enum", "default"):
            for k, c in res[ct].items():
                print(m, ct, k, f"{c['rate_a']} vs {c['rate_b']} diff {c['diff']} {c['ci95']} b/c {c['a_only']}/{c['b_only']} p={c['p']:.3g} n={c['n_items']}")
        print(m, res["natural_violations_catchable"])
    print(r["strict_only_baseline_nano"])
