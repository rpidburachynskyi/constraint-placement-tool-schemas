"""Sensitivity and robustness analyses added after the independent verification of the first draft (06.11.2026).
Everything here is exploratory: it reads the stored responses, makes no model calls, and tests no hypothesis.

    python -m src.analyze_sens   -> results/analysis_sens.json

  rejected      responses that the provider refused after validating the tool call (finish_reason "error"), the reasons
                seen when the same requests were reissued (cache/runs/diag_finish_error.jsonl), and two exclusions
  cluster       item bootstrap against a bootstrap over (function, parameter) clusters
  decomposition per condition: compliance, target not called, value breaks the constraint, gt_match, ast_valid
  by_source     panel contrasts for prose-sourced and schema-sourced items
  case          enum violations that differ only in letter case, and compliance with case ignored
  visibility    is the constraint visible elsewhere in the NONE request? subsets are chosen post hoc, so correlational
  subsets       Gemini without pattern items, pattern items without Gemini
  conversion    the conversion slice under a stricter literal-match rule
  omission      passes by allowed omission, and validity of the values actually given
  operators     empty descriptions in NONE and defaults that break the KW node
"""

from __future__ import annotations

import collections
import json
import os
import random
import re

from jsonschema import Draft202012Validator

from src.analyze import ROOT, bootstrap_diff, holm, load, mcnemar_exact
from src.analyze_more import MODELS, pool
from src.repair import FORMAT_CHECKER
from src.run import RUNS, build_tools, entries, safe_name

CONDS = ("NATURAL", "KW", "PROSE", "BOTH", "NONE")
PAIRS = [("KW", "NONE"), ("PROSE", "NONE"), ("KW", "PROSE"), ("BOTH", "KW"), ("BOTH", "PROSE")]
N = 10000


def responses() -> dict:
    """{model: {cond: {item: [row, ...]}}}, core items, API errors left out."""
    out = {}
    for m in MODELS:
        t = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in load(f"main_{m}"):
            if not r["error"] and r["ctype"] in ("enum", "format", "range"):
                t[r["cond"]][r["item"]].append(r)
        out[m] = t
    return out


def rejected_keys(model: str) -> set:
    keys = set()
    for line in open(os.path.join(RUNS, f"main_{model}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["response"].get("finish_reason") == "error":
            keys.add(r["key"])
    return keys


def rate(rows: list, field: str = "primary") -> float:
    return sum(bool(r.get(field)) for r in rows) / len(rows)


def panel(R: dict, its: list, models: list, a: str, b: str, drop=None) -> dict:
    """Per-item mean over models, then the item bootstrap. `drop` is {model: items left out for that model only}."""
    drop = drop or {}
    def mean(c, i):
        v = [rate(R[m][c][i]) for m in models if i in R[m][c] and i not in drop.get(m, ())]
        return sum(v) / len(v)
    pairs = [(mean(a, i), mean(b, i)) for i in its]
    est, lo, hi = bootstrap_diff(pairs, n=N)
    return {"n": len(its), "diff": est, "ci95": [lo, hi]}


def cluster_ci(diffs: dict, n: int = N, seed: int = 2026) -> list:
    """diffs: {cluster: [per-item difference]}; resample whole clusters."""
    rng, keys = random.Random(seed), list(diffs)
    boots = []
    for _ in range(n):
        s = c = 0
        for k in rng.choices(keys, k=len(keys)):
            s += sum(diffs[k])
            c += len(diffs[k])
        boots.append(s / c)
    boots.sort()
    return [boots[int(0.025 * n)], boots[int(0.975 * n) - 1]]


def one_model(R: dict, m: str, its: list, a: str, b: str, drop_keys=None) -> dict:
    """KW-PROSE style contrast for one model; drop_keys removes single responses."""
    k = drop_keys or set()
    get = lambda c, i: [r for r in R[m][c].get(i, []) if r["key"] not in k]
    its = [i for i in its if get(a, i) and get(b, i)]
    maj = lambda c, i: sum(bool(r["primary"]) for r in get(c, i)) * 2 > len(get(c, i))
    bb = sum(1 for i in its if maj(a, i) and not maj(b, i))
    cc = sum(1 for i in its if not maj(a, i) and maj(b, i))
    est, lo, hi = bootstrap_diff([(rate(get(a, i)), rate(get(b, i))) for i in its], n=N)
    return {"n": len(its), "rate_a": sum(rate(get(a, i)) for i in its) / len(its), "rate_b": sum(rate(get(b, i)) for i in its) / len(its),
            "diff": est, "ci95": [lo, hi], "a_only": bb, "b_only": cc, "p": mcnemar_exact(bb, cc, "two-sided")}


def rejected(R: dict, core: list, P: dict) -> dict:
    out = {"by_model": {}, "reissued": {}}
    cs = set(core)
    all_rows = {}
    for m in MODELS:
        keys = rejected_keys(m)
        all_rows[m] = keys
        if keys:
            c = collections.Counter(r["cond"] for t in R[m].values() for rows in t.values() for r in rows if r["key"] in keys)
            out["by_model"][m] = {"all_items": len(keys), "core": sum(c.values()), "core_by_cond": dict(c)}
    oss = "gpt-oss-20b"
    kk = collections.Counter((P[r["item"]]["ctype"], r["cond"]) for t in R[oss].values() for rows in t.values() for r in rows if r["key"] in all_rows[oss])
    out["gpt_oss_core_by_type"] = {f"{a}:{b}": n for (a, b), n in sorted(kk.items())}
    bad = {r["item"] for t in R[oss].values() for rows in t.values() for r in rows if r["key"] in all_rows[oss]}
    out["gpt_oss_items_touched"] = len(bad)
    keep = [i for i in core if i not in bad]
    fkw = [i for i in core if P[i]["ctype"] == "format" and "pattern" not in P[i]["keywords"]]
    out["gpt_oss"] = {"as_scored": one_model(R, oss, core, "KW", "PROSE"),
                      "responses_dropped": one_model(R, oss, core, "KW", "PROSE", all_rows[oss]),
                      "items_excluded": one_model(R, oss, keep, "KW", "PROSE"),
                      "format_keyword_as_scored": one_model(R, oss, fkw, "KW", "PROSE"),
                      "format_keyword_items_excluded": one_model(R, oss, [i for i in fkw if i not in bad], "KW", "PROSE")}
    out["panel_KW-PROSE"] = {"as_scored": panel(R, core, MODELS, "KW", "PROSE"),
                             "gpt_oss_items_excluded": panel(R, core, MODELS, "KW", "PROSE", {oss: bad})}
    path = os.path.join(RUNS, "diag_finish_error.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rep = collections.Counter()
    target = collections.Counter()
    kinds = collections.Counter()
    for r in rows:
        if r["run"] != "main_gpt-oss-20b":
            continue
        ch = r["body"]["choices"][0]
        again = ch.get("finish_reason") == "error"
        rep[(r["cond"], "again" if again else "passed")] += 1
        if again:
            msg = ch["error"]["message"]
            it = P[r["item"]]
            schema_err = "did not match schema" in msg
            kinds["schema" if schema_err else "parse"] += 1
            if schema_err and r["item"] in cs and f"for tool {safe_name(it['function'])} " in msg and f"`/{it['param']}" in msg:
                target[(r["cond"], it["ctype"])] += 1
    out["reissued"] = {"n": sum(rep.values()), "failed_again": sum(v for (c, s), v in rep.items() if s == "again"),
                       "by_cond": {f"{c}:{s}": v for (c, s), v in sorted(rep.items())}, "kinds": dict(kinds),
                       "target_parameter_core": {f"{c}:{t}": v for (c, t), v in sorted(target.items())}}
    return out


def cluster(R: dict, core: list, P: dict) -> dict:
    def mean(ms, c, i):
        return sum(rate(R[m][c][i]) for m in ms) / len(ms)
    clusters = collections.defaultdict(list)
    for i in core:
        clusters[(P[i]["function"], P[i]["param"])].append(i)
    out = {"items": len(core), "clusters": len(clusters), "largest": max(map(len, clusters.values()))}
    wo = [m for m in MODELS if m != "gemini-2.5-flash-lite"]
    fm = lambda k: [i for i in core if P[i]["ctype"] == "format" and ("pattern" in P[i]["keywords"]) == (k == "pattern")]
    subsets = {"all": (core, MODELS), "all_without_gemini": (core, wo), "format_keyword": (fm("format"), MODELS),
               "pattern": (fm("pattern"), MODELS), "pattern_without_gemini": (fm("pattern"), wo)}
    for name, (its, ms) in subsets.items():
        out[name] = {}
        s = set(its)
        for a, b in PAIRS[:4]:
            d = {k: [mean(ms, a, i) - mean(ms, b, i) for i in v if i in s] for k, v in clusters.items()}
            d = {k: v for k, v in d.items() if v}
            est, lo, hi = bootstrap_diff([(mean(ms, a, i), mean(ms, b, i)) for i in its], n=N)
            out[name][f"{a}-{b}"] = {"n": len(its), "clusters": len(d), "diff": est, "item_ci95": [lo, hi], "cluster_ci95": cluster_ci(d)}
    return out


def decomposition(R: dict, core: list, keys: dict) -> dict:
    out = {}
    for c in CONDS:
        rows = [r for m in MODELS for i in core for r in R[m][c].get(i, [])]
        n = len(rows)
        tgt = [r for r in rows if r["target_called"]]
        given = [r for r in rows if r.get("valid_given_present") is not None]
        rej = sum(1 for m in MODELS for i in core for r in R[m][c].get(i, []) if r["key"] in keys[m])
        out[c] = {"n": n, "compliance": rate(rows), "target_not_called": 1 - len(tgt) / n, "provider_rejected": rej,
                  "values_given": len(given), "violating_values": sum(1 for r in given if not r["valid_given_present"]),
                  "valid_given_present": rate(given, "valid_given_present"), "gt_match": rate(rows, "gt_match"),
                  "ast_valid": rate(rows, "ast_valid"), "primary_given_target": rate(tgt)}
    return out


def by_source(R: dict, core: list, P: dict) -> dict:
    out = {}
    for s in ("prose", "schema"):
        its = [i for i in core if P[i]["source"] == s]
        o = {"n": len(its), "by_type": dict(collections.Counter(P[i]["ctype"] for i in its))}
        for a, b in PAIRS[:3]:
            o[f"{a}-{b}"] = panel(R, its, MODELS, a, b)
        o["KW-PROSE_by_model"] = {m: one_model(R, m, its, "KW", "PROSE")["diff"] for m in MODELS}
        out[s] = o
    return out


def case_sensitivity(R: dict, core: list, P: dict) -> dict:
    """Primary with enum compared case-insensitively. A value differing only in case stays a violation in the paper."""
    enum_vals = {i: P[i]["keywords"].get("enum") or P[i]["keywords"].get("items.enum") for i in core if P[i]["ctype"] == "enum"}

    def only_case(i, r):
        low = {str(v).lower() for v in enum_vals[i]}
        vals = [v for v in r.get("values", []) if v != "<missing>"]
        flat = [x for v in vals for x in (v if isinstance(v, list) else [v])]
        return bool(flat) and all(str(x).lower() in low for x in flat)

    out = {"enum_violations": {}}
    fixed = collections.defaultdict(lambda: collections.defaultdict(dict))
    for c in CONDS:
        v = co = 0
        for m in MODELS:
            for i in core:
                res = []
                for r in R[m][c].get(i, []):
                    ok = bool(r["primary"])
                    if i in enum_vals and r["target_called"] and r.get("valid_given_present") is False:
                        v += 1
                        if only_case(i, r):
                            co += 1
                            ok = True
                    res.append(ok)
                fixed[c][m][i] = sum(res) / len(res)
        out["enum_violations"][c] = {"violating": v, "case_only": co}
    mean = lambda c, i: sum(fixed[c][m][i] for m in MODELS) / len(MODELS)
    enum_items = list(enum_vals)
    for name, its in (("all", core), ("enum", enum_items)):
        out[name] = {"rate": {c: sum(mean(c, i) for i in its) / len(its) for c in CONDS}}
        for a, b in PAIRS[:3]:
            est, lo, hi = bootstrap_diff([(mean(a, i), mean(b, i)) for i in its], n=N)
            out[name][f"{a}-{b}"] = {"diff": est, "ci95": [lo, hi]}
    return out


DATEISH = re.compile(r"\b\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?\b|\b\d{2}:\d{2}(?::\d{2})?\b"
                     r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\b[\w.+-]+@[\w-]+\.\w+\b")
TOKEN = re.compile(r"\b(?:YYYY|yyyy|YY|yy|MM|mm|DD|dd|HH|hh|SS|ss)(?:[-/.:T ](?:YYYY|yyyy|YY|yy|MM|mm|DD|dd|HH|hh|SS|ss))+Z?\b")


def has_value(v, text: str) -> bool:
    s = str(v)
    if isinstance(v, str) and len(s) < 3 and not s.isdigit():
        return re.search(r"['\"`]" + re.escape(s) + r"['\"`]", text) is not None
    return re.search(r"(?<![\w.])" + re.escape(s) + r"(?![\w])", text) is not None


def gt_values(it: dict) -> list:
    e = entries()[it["task_id"]]
    return [a for g in e["ground_truth"] if it["function"] in g for a in g[it["function"]].get(it["param"], [""]) if a != ""]


def visible(it: dict) -> dict:
    """What the NONE request of this item still shows of the constraint, surface by surface."""
    tools, _ = build_tools(it, "NONE")
    k = next(j for j, t in enumerate(tools) if t["function"]["name"] == safe_name(it["function"]))
    f = tools[k]["function"]
    node = f["parameters"]["properties"][it["param"]]
    surfaces = {"own": node.get("description") or "", "function": f.get("description") or "",
                "siblings": " ".join(json.dumps(v, ensure_ascii=False) for p, v in f["parameters"]["properties"].items() if p != it["param"]),
                "other_tools": " ".join(json.dumps(t["function"], ensure_ascii=False) for j, t in enumerate(tools) if j != k)}
    kw = it["keywords"]
    default = node.get("default")
    if it["ctype"] == "enum":
        vals = kw.get("enum") or kw.get("items.enum")
        seen = {str(v) for t in surfaces.values() for v in vals if has_value(v, t)}
        own = sum(has_value(v, surfaces["own"]) for v in vals)
        if default in vals:
            seen.add(str(default))
        gt = [str(g[0] if isinstance(g, list) and g else g) for g in gt_values(it)]
        return {"leak": len(seen) >= len(vals) or any(g in seen for g in gt), "own_ge2": own >= 2, "own_all": own == len(vals),
                "default_member": default in vals, "any_own": own > 0 or default in vals}
    if it["ctype"] == "format":
        n = dict(next(t for t in build_tools(it, "KW")[0] if t["function"]["name"] == safe_name(it["function"]))["function"]["parameters"]["properties"][it["param"]])
        n = {a: b for a, b in n.items() if a not in ("description", "default")}
        v = Draft202012Validator(n, format_checker=FORMAT_CHECKER)
        tmpl = it["sentence"].replace("Use the format ", "").rstrip(".").upper()
        hit = {}
        for s, t in surfaces.items():
            word = []
            if "uuid" in str(kw):
                word = re.findall(r"\bUUID\b", t)
            if kw.get("format") == "email":
                word = re.findall(r"e-?mail", t, re.I)
            if kw.get("format") == "date-time":
                word = re.findall(r"ISO ?-?8601|RFC ?3339", t)
            hit[s] = bool([m for m in DATEISH.finditer(t) if v.is_valid(m.group(0))] or [m for m in TOKEN.finditer(t) if m.group(0).upper() == tmpl] or word)
        conform_default = isinstance(default, str) and v.is_valid(default) and default not in ("null", "today") and bool(DATEISH.search(default))
        return {"leak": any(hit.values()) or conform_default, "own": hit["own"] or conform_default}
    bounds = list(kw.values())
    return {"leak": bool(bounds) and all(any(has_value(b, t) for t in surfaces.values()) for b in bounds)}


def visibility(R: dict, core: list, P: dict) -> dict:
    V = {i: visible(P[i]) for i in core}
    mean = lambda c, i: sum(rate(R[m][c][i]) for m in MODELS) / len(MODELS)

    def rep(its):
        if not its:
            return {"n": 0}
        o = {"n": len(its), "rate": {c: sum(mean(c, i) for i in its) / len(its) for c in CONDS}}
        for a, b in PAIRS[:3]:
            est, lo, hi = bootstrap_diff([(mean(a, i), mean(b, i)) for i in its], n=N)
            o[f"{a}-{b}"] = {"diff": est, "ci95": [lo, hi]}
        return o

    out = {"clean": rep([i for i in core if not V[i]["leak"]]), "visible": rep([i for i in core if V[i]["leak"]]),
           "visible_by_type": dict(collections.Counter(P[i]["ctype"] for i in core if V[i]["leak"]))}
    for c in ("enum", "format", "range"):
        its = [i for i in core if P[i]["ctype"] == c]
        out[c] = {"clean": rep([i for i in its if not V[i]["leak"]]), "visible": rep([i for i in its if V[i]["leak"]])}
    en = [i for i in core if P[i]["ctype"] == "enum"]
    out["enum_counts"] = {"items": len(en), "own_description_ge2": sum(V[i]["own_ge2"] for i in en), "own_description_all": sum(V[i]["own_all"] for i in en),
                          "default_is_member": sum(V[i]["default_member"] for i in en), "any_own": sum(V[i]["any_own"] for i in en)}
    out["enum_list_in_own_description"] = rep([i for i in en if V[i]["own_ge2"]])
    out["enum_no_list_in_own_description"] = rep([i for i in en if not V[i]["own_ge2"]])
    dates = [i for i in core if P[i]["keywords"].get("format") == "date"]
    out["format_date"] = {"all": rep(dates), "clean": rep([i for i in dates if not V[i]["leak"]]), "visible": rep([i for i in dates if V[i]["leak"]])}
    return out


def subsets(R: dict, core: list, P: dict) -> dict:
    g = "gemini-2.5-flash-lite"
    nopat = [i for i in core if "pattern" not in P[i]["keywords"]]
    pat = [i for i in core if "pattern" in P[i]["keywords"]]
    wo = [m for m in MODELS if m != g]
    return {"gemini_without_pattern": {f"{a}-{b}": one_model(R, g, nopat, a, b) for a, b in PAIRS[:3]},
            "pattern_without_gemini": {f"{a}-{b}": panel(R, pat, wo, a, b) for a, b in PAIRS[:3]},
            "gemini_format_date": {f"{a}-{b}": one_model(R, g, [i for i in core if P[i]["keywords"].get("format") == "date"], a, b) for a, b in PAIRS[:3]}}


def conversion(R: dict, core: list, P: dict) -> dict:
    def stricter(i):
        it = P[i]
        e = entries()[it["task_id"]]
        text = " ".join(m.get("content") or "" for t in e["question"] for m in t).lower()
        def lit(a):
            if isinstance(a, list):
                return len(a) > 0 and all(lit(x) for x in a)
            if isinstance(a, float) and a.is_integer():
                return bool(re.search(r"(?<![\d.])%d(?:\.0+)?(?![\d])" % int(a), text))
            if isinstance(a, bool):
                return False
            return re.search(r"(?<![\w])" + re.escape(str(a).lower()) + r"(?![\w])", text) is not None
        gt = [g[it["function"]].get(it["param"], [""]) for g in e["ground_truth"] if it["function"] in g]
        return not any(lit(a) for alts in gt for a in alts if a != "" and a is not None)

    old = [i for i in core if P[i].get("needs_conversion")]
    new = [i for i in core if stricter(i)]
    out = {"n_stored_rule": len(old), "n_stricter_rule": len(new), "flips": len(set(old) ^ set(new)), "KW-PROSE": {}}
    for m in MODELS:
        out["KW-PROSE"][m] = {"stored": one_model(R, m, old, "KW", "PROSE"), "stricter": one_model(R, m, new, "KW", "PROSE")}
    gem = "gemma-3-27b"
    maj = lambda i, c: sum(bool(r["primary"]) for r in R[gem][c][i]) * 2 > len(R[gem][c][i])
    disc = [i for i in old if maj(i, "KW") != maj(i, "PROSE")]
    out["gemma_discordant_by_parameter"] = collections.Counter(f"{P[i]['function']}.{P[i]['param']}" for i in disc).most_common(3)
    return out


def omission(R: dict, core: list, P: dict) -> dict:
    out = {}
    for t in ("enum", "format", "range"):
        o = {}
        for c in ("NONE", "KW"):
            rows = [r for m in MODELS for i in core if P[i]["ctype"] == t for r in R[m][c].get(i, [])]
            ok = [r for r in rows if r["primary"]]
            o[c] = {"passes": len(ok), "by_omission": sum(1 for r in ok if r.get("valid_given_present") is None),
                    "valid_given_present": rate([r for r in rows if r.get("valid_given_present") is not None], "valid_given_present")}
        out[t] = o
    return out


def operators(core: list, P: dict) -> dict:
    empty = collections.Counter()
    bad_default = collections.Counter()
    for i in core:
        it = P[i]
        name = safe_name(it["function"])
        none = next(t for t in build_tools(it, "NONE")[0] if t["function"]["name"] == name)["function"]["parameters"]["properties"][it["param"]]
        kw = next(t for t in build_tools(it, "KW")[0] if t["function"]["name"] == name)["function"]["parameters"]["properties"][it["param"]]
        nat = next(t for t in build_tools(it, "NATURAL")[0] if t["function"]["name"] == name)["function"]["parameters"]["properties"][it["param"]]
        if not (none.get("description") or "").strip() and (nat.get("description") or "").strip():
            empty[it["ctype"]] += 1
        if "default" in kw:
            v = Draft202012Validator({a: b for a, b in kw.items() if a not in ("description", "default")}, format_checker=FORMAT_CHECKER)
            if not v.is_valid(kw["default"]):
                bad_default[it["ctype"]] += 1
    return {"empty_description_in_NONE": dict(empty), "empty_total": sum(empty.values()),
            "default_breaks_KW_node": dict(bad_default), "default_breaks_total": sum(bad_default.values())}


def violations(R: dict, core: list, P: dict) -> dict:
    """Value violations alone: a response breaks the constraint with a value it gave. Item level uses the majority of the
    three repetitions, and an item counts for a condition when at least two repetitions break the constraint."""
    bad = lambda r: r.get("valid_given_present") is False
    maj = lambda m, c, i: sum(bad(r) for r in R[m][c][i]) * 2 > len(R[m][c][i])
    kind = lambda i: "pattern" if "pattern" in P[i]["keywords"] else P[i]["ctype"]
    out = {"by_model": {}, "by_kind": {}}
    tot = [0, 0]
    for m in MODELS:
        a = sum(1 for i in core if maj(m, "KW", i) and not maj(m, "PROSE", i))
        b = sum(1 for i in core if maj(m, "PROSE", i) and not maj(m, "KW", i))
        out["by_model"][m] = {"kw_only": a, "prose_only": b, "p": mcnemar_exact(a, b, "two-sided")}
        tot[0] += a
        tot[1] += b
    out["panel"] = {"kw_only": tot[0], "prose_only": tot[1]}
    out["gemini_without_pattern"] = {"kw_only": sum(1 for i in core if kind(i) != "pattern" and maj("gemini-2.5-flash-lite", "KW", i) and not maj("gemini-2.5-flash-lite", "PROSE", i)),
                                     "prose_only": sum(1 for i in core if kind(i) != "pattern" and maj("gemini-2.5-flash-lite", "PROSE", i) and not maj("gemini-2.5-flash-lite", "KW", i))}
    for k in ("enum", "format", "pattern", "range"):
        out["by_kind"][k] = {c: sum(bad(r) for m in MODELS for i in core if kind(i) == k for r in R[m][c].get(i, [])) for c in CONDS}
        out["by_kind"][k]["responses"] = sum(len(R[m]["KW"].get(i, [])) for m in MODELS for i in core if kind(i) == k)
    g = "gemini-2.5-flash-lite"
    out["gemini_by_kind"] = {k: {c: sum(bad(r) for i in core if kind(i) == k for r in R[g][c].get(i, [])) for c in CONDS} for k in ("format", "pattern")}
    return out


def concentration(R: dict, core: list, P: dict) -> dict:
    """Where the KW violations on format and pattern sit, and the panel contrast without the largest parameter."""
    bad = lambda r: r.get("valid_given_present") is False
    fp = [i for i in core if P[i]["ctype"] == "format"]
    c = collections.Counter()
    by_model = collections.Counter()
    for m in MODELS:
        for i in fp:
            n = sum(bad(r) for r in R[m]["KW"][i])
            c[f"{P[i]['function']}.{P[i]['param']}"] += n
            by_model[m] += n
    top = c.most_common(1)[0][0]
    mean = lambda k, i: sum(rate(R[m][k][i]) for m in MODELS) / len(MODELS)
    rest = [i for i in core if f"{P[i]['function']}.{P[i]['param']}" != top]
    fmt_rest = [i for i in fp if i in set(rest) and "pattern" not in P[i]["keywords"]]
    one = [i for i in core if i not in set(rest)]
    out = {"kw_format_pattern_violations": sum(c.values()), "by_parameter": c.most_common(4), "by_model": dict(by_model),
           "without_gemini": sum(v for m, v in by_model.items() if m != "gemini-2.5-flash-lite"),
           "top_parameter": {"n": len(one), "KW": sum(mean("KW", i) for i in one) / len(one), "PROSE": sum(mean("PROSE", i) for i in one) / len(one)}}
    for name, its in (("core_without_top", rest), ("format_keyword_without_top", fmt_rest)):
        est, lo, hi = bootstrap_diff([(mean("KW", i), mean("PROSE", i)) for i in its], n=N)
        out[name] = {"n": len(its), "KW-PROSE": est, "ci95": [lo, hi]}
    return out


def by_category(R: dict, core: list, P: dict) -> dict:
    mean = lambda k, i: sum(rate(R[m][k][i]) for m in MODELS) / len(MODELS)
    out = {}
    for name, its in (("live_multiple", [i for i in core if P[i]["category"] == "live_multiple"]), ("others", [i for i in core if P[i]["category"] != "live_multiple"])):
        out[name] = {"n": len(its)}
        for a, b in PAIRS[:3]:
            est, lo, hi = bootstrap_diff([(mean(a, i), mean(b, i)) for i in its], n=N)
            out[name][f"{a}-{b}"] = {"diff": est, "ci95": [lo, hi]}
    return out


def ast_gap(R: dict, P: dict) -> dict:
    """Violating NONE responses that BFCL's AST checker accepts, split by what the value looks like."""
    o = collections.Counter()
    for m in MODELS:
        for i, rows in R[m]["NONE"].items():
            for r in rows:
                if r.get("valid_given_present") is False and r.get("ast_valid"):
                    o["accepted"] += 1
                    o["gt_match"] += bool(r.get("gt_match"))
                    if P[i]["ctype"] == "enum":
                        o["enum"] += 1
                        low = {str(v).lower() for v in P[i]["keywords"].get("enum") or P[i]["keywords"].get("items.enum")}
                        flat = [x for v in r["values"] if v != "<missing>" for x in (v if isinstance(v, list) else [v])]
                        o["enum_literal_form_only"] += bool(flat) and all(str(x).lower() in low for x in flat)
    return dict(o)


def conversion_holm(conv: dict) -> dict:
    """The Holm family of src.analyze with the KW-PROSE conversion p-values of the stricter rule put in."""
    a = json.load(open(os.path.join(ROOT, "results", "analysis_main.json"), encoding="utf-8"))
    ps = {(r, g, k): c["p"] for r, x in a.items() for g, gg in x["groups"].items() for k, c in gg["contrasts"].items() if "p_holm" in c}
    for k in ps:
        if k[1].endswith("conversion") and k[2] == "KW-PROSE":
            ps[k] = conv["KW-PROSE"][k[0].replace("main_", "")]["stricter"]["p"]
    return {k[0].replace("main_", ""): v for k, v in holm(ps).items() if k[1].endswith("conversion") and k[2] == "KW-PROSE"}


def main() -> dict:
    P = pool()
    core = json.load(open(os.path.join(ROOT, "results", "main_items_core.json"), encoding="utf-8"))
    R = responses()
    keys = {m: rejected_keys(m) for m in MODELS}
    out = {"rejected": rejected(R, core, P), "cluster": cluster(R, core, P), "decomposition": decomposition(R, core, keys),
           "by_source": by_source(R, core, P), "case": case_sensitivity(R, core, P), "visibility": visibility(R, core, P),
           "subsets": subsets(R, core, P), "conversion": conversion(R, core, P), "omission": omission(R, core, P),
           "operators": operators(core, P), "violations": violations(R, core, P), "ast_gap": ast_gap(R, P),
           "concentration": concentration(R, core, P), "by_category": by_category(R, core, P)}
    out["conversion"]["holm_stricter"] = conversion_holm(out["conversion"])
    json.dump(out, open(os.path.join(ROOT, "results", "analysis_sens.json"), "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=0)[:400])
