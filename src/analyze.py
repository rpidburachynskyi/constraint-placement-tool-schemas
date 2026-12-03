"""Paired analysis of scored runs, as pre-registered in prereg.md.

For each run (one model x mode) and each group of constraint types:
  * rate per condition = mean over items of the item's rep-averaged primary outcome;
  * for each contrast (A vs B): exact McNemar test on item-level majority outcomes (>= 2 of 3 reps), and the
    difference of rep-averaged means with a 95 % item bootstrap interval (10 000 resamples, seed 2026);
  * Holm-Bonferroni over every confirmatory test in the call.

    python -m src.analyze <run> [<run> ...]  -> results/analysis_<tag>.json
"""

from __future__ import annotations

import collections
import json
import math
import os
import random
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
GROUPS = {"main (format+range+enum)": {"format", "range", "enum"},
          "main (format+range+enum) | conversion": {"format", "range", "enum"}, "format": {"format"}, "range": {"range"},
          "enum": {"enum"}, "default": {"default"}, "required": {"required"}}
CONFIRMATORY_GROUPS = ("main (format+range+enum)", "main (format+range+enum) | conversion")
CONTRASTS = [("KW", "NONE", "greater"), ("PROSE", "NONE", "greater"), ("KW", "PROSE", "two-sided"),
             ("BOTH", "KW", "greater-or-equal"), ("BOTH", "PROSE", "greater-or-equal"), ("BOTH", "NATURAL", "two-sided")]


def mcnemar_exact(b: int, c: int, alternative: str) -> float:
    """b: A correct & B wrong, c: A wrong & B correct. One-sided 'greater' tests A > B."""
    n = b + c
    if n == 0:
        return 1.0
    def lower(k):  # P(X <= k), X ~ Bin(n, 0.5); exact integers, so tiny tails do not underflow to 0
        return sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    def upper(k):  # P(X >= k)
        return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    if alternative == "greater":
        return upper(b)
    if alternative == "less":
        return lower(b)
    return min(1.0, 2 * min(lower(b), upper(b)))


def bootstrap_diff(pairs: list[tuple[float, float]], n: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    rng = random.Random(seed)
    d = [a - b for a, b in pairs]
    est = sum(d) / len(d)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return est, boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def _pool() -> dict:
    with open(os.path.join(ROOT, "results", "pool.jsonl"), encoding="utf-8") as f:
        return {json.loads(l)["id"]: json.loads(l) for l in f}


def load(run: str) -> list[dict]:
    with open(os.path.join(ROOT, "results", f"scores_{run}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def analyze(runs: list[str]) -> dict:
    report, confirm = {}, {}
    for run in runs:
        rows = [r for r in load(run) if not r["error"]]
        errors = sum(1 for r in load(run) if r["error"])
        by = collections.defaultdict(list)  # (item, cond) -> outcomes
        meta = {}
        pool = _pool()
        for r in rows:
            by[(r["item"], r["cond"])].append(bool(r.get("primary")))
            meta[r["item"]] = r["ctype"] + ("+conv" if pool[r["item"]].get("needs_conversion") else "")
        conds = sorted({c for _, c in by})
        items_all = sorted(meta)
        # keep only items with every condition present (paired design)
        complete = [i for i in items_all if all((i, c) in by for c in conds)]
        rr = {"errors": errors, "items": len(items_all), "complete_items": len(complete), "groups": {}}
        for g, types in GROUPS.items():
            its = [i for i in complete if meta[i].split("+")[0] in types and (not g.endswith("| conversion") or "+conv" in meta[i])]
            if not its:
                continue
            avg = {(i, c): sum(by[(i, c)]) / len(by[(i, c)]) for i in its for c in conds}
            maj = {(i, c): sum(by[(i, c)]) * 2 > len(by[(i, c)]) for i in its for c in conds}
            other = {}
            for k in ("ast_valid", "gt_match", "parsed", "target_called"):
                vals = collections.defaultdict(list)
                for r in rows:
                    if r["item"] in its:
                        vals[r["cond"]].append(bool(r.get(k)))
                other[k] = {c: round(sum(v) / len(v), 8) for c, v in vals.items()}
            gr = {"n_items": len(its), "rate": {c: round(sum(avg[(i, c)] for i in its) / len(its), 8) for c in conds},
                  "secondary": other, "contrasts": {}}
            for a, b, alt in CONTRASTS:
                if a not in conds or b not in conds:
                    continue
                bb = sum(1 for i in its if maj[(i, a)] and not maj[(i, b)])
                cc = sum(1 for i in its if not maj[(i, a)] and maj[(i, b)])
                test_alt = "less" if alt == "greater-or-equal" else alt  # H4: test for harm (A < B)
                p = mcnemar_exact(bb, cc, test_alt)
                est, lo, hi = bootstrap_diff([(avg[(i, a)], avg[(i, b)]) for i in its])
                key = f"{a}-{b}"
                gr["contrasts"][key] = {"a_only": bb, "b_only": cc, "test": test_alt, "p": p,
                                        "diff": round(est, 8), "ci95": [round(lo, 8), round(hi, 8)]}
                if g in CONFIRMATORY_GROUPS:
                    confirm[(run, g, key)] = p
            rr["groups"][g] = gr
        report[run] = rr
    adj = holm(confirm)
    for (run, g, key), p in adj.items():
        report[run]["groups"][g]["contrasts"][key]["p_holm"] = p
    return report


if __name__ == "__main__":
    runs = sys.argv[1:]
    tag = runs[0].split("_")[0] if all(r.split("_")[0] == runs[0].split("_")[0] for r in runs) else "mixed"
    rep = analyze(runs)
    with open(os.path.join(ROOT, "results", f"analysis_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for run, rr in rep.items():
        print(f"\n== {run}: items {rr['items']}, complete {rr['complete_items']}, errors {rr['errors']}")
        for g, gr in rr["groups"].items():
            print(f"  {g} (n={gr['n_items']}): " + " ".join(f"{c}={v:.2f}" for c, v in gr["rate"].items()))
            for k, c in gr["contrasts"].items():
                ph = f" holm={c['p_holm']:.3g}" if "p_holm" in c else ""
                print(f"     {k}: diff {c['diff']:+.3f} [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] "
                      f"b/c {c['a_only']}/{c['b_only']} p={c['p']:.3g}{ph}")
