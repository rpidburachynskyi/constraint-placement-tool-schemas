"""Tables of the article, generated from results/*.json so that no number is typed by hand.

    python -m src.tables  -> draft/tables.json   {"T1": {"en": {"caption":..., "head":[...], "rows":[...]}, "uk": {...}}, ...}
"""

from __future__ import annotations

import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS = [("qwen3-14b", "Qwen3-14B", "DeepInfra"), ("gpt-5-nano", "GPT-5 nano", "OpenAI"), ("gpt-5-mini", "GPT-5 mini", "OpenAI"),
          ("claude-haiku-5.5", "Claude Haiku 5.5", "Anthropic"), ("gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite", "Google AI Studio"),
          ("mistral-small-3.2", "Mistral Small 3.2 24B", "Mistral"), ("gpt-oss-20b", "gpt-oss-20b", "Groq"), ("gemma-3-27b", "Gemma 3 27B", "DeepInfra")]
PROBE = {"qwen3-14b": "qwen/qwen3-14b:DeepInfra", "gpt-5-nano": "openai/gpt-5-nano:OpenAI", "gpt-5-mini": "openai/gpt-5-mini:OpenAI",
         "claude-haiku-5.5": "anthropic/claude-haiku-5.5:Anthropic", "gemini-2.5-flash-lite": "google/gemini-2.5-flash-lite:Google AI Studio",
         "mistral-small-3.2": "mistralai/mistral-small-3.2-24b-instruct:Mistral", "gpt-oss-20b": "openai/gpt-oss-20b:Groq",
         "gemma-3-27b": "google/gemma-3-27b-it:DeepInfra"}
J = lambda n: json.load(open(os.path.join(ROOT, "results", n), encoding="utf-8"))


def dec(x: str, lang: str) -> str:
    return x.replace(".", ",").replace("-", "−") if lang == "uk" else x.replace("-", "−")


def pp(x: float, lang: str) -> str:
    return dec(f"{x * 100:+.1f}", lang)


def ci(c: list, lang: str) -> str:
    sep = "; " if lang == "uk" else ", "
    return "[" + dec(f"{c[0] * 100:+.1f}", lang) + sep + dec(f"{c[1] * 100:+.1f}", lang) + "]"


def pct(x: float, lang: str) -> str:
    return dec(f"{x * 100:.1f}", lang)


def pv(p: float, lang: str) -> str:
    s = "< 0.001" if p < 0.001 else f"{p:.3f}"
    return s.replace(".", ",") if lang == "uk" else s


def t_census(lang: str) -> dict:
    c = J("census.json")
    names = {"enum": "enum", "format": "format / pattern", "range": "range" if lang == "en" else "діапазон", "default": "default"}
    rows = []
    for k, n in names.items():
        row = [n]
        for corpus in ("bfcl", "automatelab"):
            row += [str(c[corpus].get(f"{k}:schema", 0)), str(c[corpus].get(f"{k}:prose_extractable", 0)), str(c[corpus].get(f"{k}:prose_cue_only", 0))]
        rows.append(row)
    if lang == "en":
        return {"caption": f"Constraints by location: BFCL ({c['bfcl']['params']} parameters, {c['bfcl']['tools']} tools) and the MCP catalog ({c['automatelab']['params']} parameters, {c['automatelab']['tools']} tools)",
                "head": ["Constraint", "BFCL: keyword", "BFCL: prose, extracted", "BFCL: prose, cue only", "MCP: keyword", "MCP: prose, extracted", "MCP: prose, cue only"], "rows": rows}
    return {"caption": f"Обмеження за місцем запису: BFCL ({c['bfcl']['params']} параметри, {c['bfcl']['tools']} інструментів) і каталог MCP ({c['automatelab']['params']} параметрів, {c['automatelab']['tools']} інструментів)",
            "head": ["Обмеження", "BFCL: ключове слово", "BFCL: опис, витягнуто", "BFCL: опис, лише ознака", "MCP: ключове слово", "MCP: опис, витягнуто", "MCP: опис, лише ознака"], "rows": rows}


def t_models(lang: str) -> dict:
    p = J("probe_transmission.json")
    rows = []
    for m, n, prov in MODELS:
        r = p.get(PROBE[m]) if PROBE[m] else None
        cells = [f"{r[k]['ok']}/5" for k in ("enum", "pattern", "range", "const_items")] if r else ["–"] * 4
        rows.append([n, prov] + cells)
    for prov in ("DeepInfra", "Amazon Bedrock"):
        r = p[f"openai/gpt-oss-20b:{prov}"]
        rows.append(["gpt-oss-20b " + ("(probe only)" if lang == "en" else "(лише проба)"), prov] + [f"{r[k]['ok']}/5" for k in ("enum", "pattern", "range", "const_items")])
    head = ["Model", "Provider", "enum", "pattern", "range", "array items"] if lang == "en" else ["Модель", "Провайдер", "enum", "pattern", "діапазон", "елементи масиву"]
    cap = "Models, pinned providers (all through OpenRouter) and keyword probes (compliant calls out of 5; `format` was not probed)" if lang == "en" else "Моделі, закріплені провайдери (усі через OpenRouter) і проби ключових слів (правильних викликів із 5; `format` не перевірявся)"
    return {"caption": cap, "head": head, "rows": rows}


def t_main(lang: str) -> dict:
    a = J("analysis_main.json")
    rows = []
    for m, n, _ in MODELS:
        g = a[f"main_{m}"]["groups"]["main (format+range+enum)"]
        c = g["contrasts"]
        rows.append([n, str(g["n_items"])] + [pct(g["rate"][k], lang) for k in ("NATURAL", "KW", "PROSE", "BOTH", "NONE")] +
                    [f"{pp(c[k]['diff'], lang)} {ci(c[k]['ci95'], lang)}" for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")] + [pv(c["KW-PROSE"]["p_holm"], lang)])
        if m == "gemini-2.5-flash-lite":
            w = J("analysis_sens.json")["subsets"]["gemini_without_pattern"]
            rows.append([n + (", without `pattern`" if lang == "en" else ", без `pattern`"), str(w["KW-NONE"]["n"]), "–", pct(w["KW-NONE"]["rate_a"], lang),
                         pct(w["PROSE-NONE"]["rate_a"], lang), "–", pct(w["KW-NONE"]["rate_b"], lang)] +
                        [f"{pp(w[k]['diff'], lang)} {ci(w[k]['ci95'], lang)}" for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")] + ["–"])
    head = ["Model", "n", "NAT.", "KW", "PROSE", "BOTH", "NONE", "KW − NONE", "PROSE − NONE", "KW − PROSE", "p (Holm)"] if lang == "en" else \
           ["Модель", "n", "NAT.", "KW", "PROSE", "BOTH", "NONE", "KW − NONE", "PROSE − NONE", "KW − PROSE", "p (Голм)"]
    cap = "Compliance on the core items, % and percentage points with 95% intervals; p (Holm) for KW − PROSE" if lang == "en" else "Відповідність на основних пунктах, % і в. п. з 95 % інтервалами; p (Голм) для KW − PROSE"
    return {"caption": cap, "head": head, "rows": rows}


def t_kinds(lang: str) -> dict:
    p = J("analysis_more.json")["pooled"]
    names = [("enum", "enum"), ("format/format", "format"), ("format/pattern", "pattern"), ("range", "range" if lang == "en" else "діапазон"), ("all", "all" if lang == "en" else "усі")]
    rows = []
    for k, n in names:
        r = p[k]
        rows.append([n, str(r["n"])] + [pct(r["rate"][c], lang) for c in ("KW", "PROSE", "BOTH", "NONE")] +
                    [f"{pp(r[c]['diff'], lang)} {ci(r[c]['ci95'], lang)}" for c in ("KW-NONE", "PROSE-NONE", "KW-PROSE")])
    head = ["Kind" if lang == "en" else "Вид", "n", "KW", "PROSE", "BOTH", "NONE", "KW − NONE", "PROSE − NONE", "KW − PROSE"]
    cap = "Mean over the eight models by constraint kind (descriptive)" if lang == "en" else "Середнє за вісьмома моделями за видом обмеження (описово)"
    return {"caption": cap, "head": head, "rows": rows}


def t_decomp(lang: str) -> dict:
    d = J("analysis_sens.json")["decomposition"]
    rows = []
    for c in ("NATURAL", "KW", "PROSE", "BOTH", "NONE"):
        r = d[c]
        rows.append([c, pct(r["compliance"], lang), pct(r["target_not_called"], lang), str(r["provider_rejected"]), f"{r['violating_values']:,}".replace(",", " " if lang == "uk" else ","),
                     pct(r["valid_given_present"], lang), pct(r["gt_match"], lang), pct(r["ast_valid"], lang)])
    if lang == "en":
        return {"caption": f"What stands behind compliance: core items, all eight models, {d['KW']['n']:,} responses per condition (%, except counts; responses rejected by the provider also count under \"function not called\")",
                "head": ["Condition", "Compliance", "Function not called", "Rejected by provider", "Responses with a violating value", "Valid among given values", "Ground-truth match", "AST accepted"], "rows": rows}
    return {"caption": "Що стоїть за відповідністю: основні пункти, вісім моделей, " + f"{d['KW']['n']:,}".replace(",", " ") + " відповідей на умову (%, крім кількостей; відхилені провайдером входять і до «функцію не викликано»)",
            "head": ["Умова", "Відповідність", "Функцію не викликано", "Відхилено провайдером", "Відповіді з порушенням значення", "Допустимі серед наданих значень", "Збіг з еталоном", "Прийнято AST"], "rows": rows}


def t_robust(lang: str) -> dict:
    s = J("analysis_sens.json")
    m = J("analysis_more.json")["pooled"]
    cell = lambda c: f"{pp(c['diff'], lang)} {ci(c['ci95'], lang)}"
    cl = lambda c: f"{pp(c['diff'], lang)} {ci(c['cluster_ci95'], lang)}"
    A = s["cluster"]["all"]
    src = s["by_source"]
    en = lang == "en"
    rows = [["Reported (item bootstrap)" if en else "Основний результат (бутстреп за пунктами)", str(m["all"]["n"])] + [cell(m["all"][k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")],
            ["Bootstrap over (function, parameter) clusters" if en else "Бутстреп за кластерами (функція, параметр)", f"{s['cluster']['clusters']}" + (" clusters" if en else " кластерів")] + [cl(A[k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")],
            ["Without Gemini 2.5 Flash-Lite" if en else "Без Gemini 2.5 Flash-Lite", str(m["all"]["n"])] + [cell(m["all_without_gemini"][k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")],
            ["gpt-oss-20b items with provider rejections excluded" if en else "Без пунктів gpt-oss-20b із відхиленнями провайдера", str(m["all"]["n"]), "–", "–", cell(s["rejected"]["panel_KW-PROSE"]["gpt_oss_items_excluded"])],
            ["Enum compared without letter case" if en else "Enum порівнюється без урахування регістру", str(m["all"]["n"])] + [cell(s["case"]["all"][k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")],
            ["Constraint not visible elsewhere in the NONE request" if en else "Обмеження не видно деінде в запиті NONE", str(s["visibility"]["clean"]["n"])] + [cell(s["visibility"]["clean"][k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")],
            ["Constraint visible elsewhere" if en else "Обмеження видно деінде", str(s["visibility"]["visible"]["n"])] + [cell(s["visibility"]["visible"][k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")],
            ["Constraint originally in the description" if en else "Обмеження спочатку в описі", str(src["prose"]["n"])] + [cell(src["prose"][k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")],
            ["Constraint originally a keyword" if en else "Обмеження спочатку в ключовому слові", str(src["schema"]["n"])] + [cell(src["schema"][k]) for k in ("KW-NONE", "PROSE-NONE", "KW-PROSE")]]
    return {"caption": "Robustness of the panel means, percentage points with 95% intervals (exploratory; subsets chosen after the run)" if en else "Стійкість середніх за панеллю, в. п. з 95 % інтервалами (розвідково; підмножини вибрано після прогону)",
            "head": ["Analysis" if en else "Аналіз", "n", "KW − NONE", "PROSE − NONE", "KW − PROSE"], "rows": rows}


def t_repair(lang: str) -> dict:
    e = J("final_ci.json")["systems"]
    g = J("gt_reject.json")
    en = lang == "en"
    sep = "; " if lang == "uk" else ", "
    two = lambda x: dec(f"{x:.2f}", lang)
    rng = lambda v, c: f"{two(v)} [{two(c[0])}{sep}{two(c[1])}]"
    rows = []
    for key, name, gk in (("deterministic", "Deterministic" if en else "Детермінований", "deterministic"), ("llm", "LLM (GPT-5 mini)", "llm")):
        s = e[key]
        t, v = s["type"]["sample"], s["value"]["sample"]
        b, a = s["type"]["bfcl"], s["type"]["automatelab"]
        rows.append([name, f"{t['k']}/{t['n']} ({pct(t['k'] / t['n'], lang)})", f"{v['k']}/{v['n']} ({pct(v['k'] / v['n'], lang)})",
                     rng(b["precision"], b["precision_ci95"]), rng(b["recall"], b["recall_ci95"]),
                     rng(a["precision"], a["precision_ci95"]), rng(a["recall"], a["recall_ci95"]), f"{g[gk]['blocked']}/{g[gk]['params']}"])
    head = ["System", "Sample precision, type level", "Sample precision, value level", "BFCL P", "BFCL R", "MCP P", "MCP R", "Ground truth blocked"] if en else \
           ["Система", "Точність на вибірці, рівень типу", "Точність на вибірці, рівень значення", "BFCL P", "BFCL R", "MCP P", "MCP R", "Заблоковано еталон"]
    cap = "Held-out evaluation against the LLM-made reference (280 parameters; P and R are stratum-weighted, type level, with 95% stratified bootstrap intervals)" if en else \
          "Відкладена перевірка щодо еталона, створеного мовними моделями (280 параметрів; P і R зважено за стратами, рівень типу, з 95 % стратифікованими бутстреп-інтервалами)"
    return {"caption": cap, "head": head, "rows": rows}


def t_downstream(lang: str) -> dict:
    x = J("analysis_extra.json")
    rows = []
    for m, n in (("qwen3-14b", "Qwen3-14B"), ("gpt-5-nano", "GPT-5 nano"), ("claude-haiku-5.5", "Claude Haiku 5.5"), ("mistral-small-3.2", "Mistral Small 3.2 24B")):
        r = x["repair"][m]["all"]
        a, b = r["REPAIRED-NATURAL"], r["LLMFIX-NATURAL"]
        v = x["repair"][m]["natural_violations_catchable"]
        rows.append([n, pct(a["rate_b"], lang), pct(a["rate_a"], lang), pct(b["rate_a"], lang), f"{pp(a['diff'], lang)} {ci(a['ci95'], lang)}", pv(a["p"], lang),
                     f"{pp(b['diff'], lang)} {ci(b['ci95'], lang)}", pv(b["p"], lang), f"{v['responses']}/{v['of_responses']}"])
    head = ["Model", "NAT.", "REP.", "LLM", "REP. − NAT.", "p", "LLM − NAT.", "p", "Violations in NAT."] if lang == "en" else \
           ["Модель", "NAT.", "REP.", "LLM", "REP. − NAT.", "p", "LLM − NAT.", "p", "Порушення в NAT."]
    cap = "Effect of repair on 413 items with the constraint in the description (REP.: deterministic repair; LLM: rewriter; exploratory, uncorrected p)" if lang == "en" else "Вплив виправлення на 413 пунктах з обмеженням в описі (REP.: детерміноване виправлення; LLM: переписувач; розвідково, p без поправки)"
    return {"caption": cap, "head": head, "rows": rows}


def main() -> None:
    fns = {"T1": t_census, "T3": t_models, "T4": t_main, "T5": t_decomp, "T6": t_kinds, "T7": t_robust, "T8": t_repair, "T9": t_downstream}
    out = {k: {l: f(l) for l in ("en", "uk")} for k, f in fns.items()}
    os.makedirs(os.path.join(ROOT, "draft"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "draft", "tables.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in out.items():
        t = v["en"]
        print(k, t["caption"]); print(" | ".join(t["head"]))
        for r in t["rows"]:
            print(" | ".join(r))


if __name__ == "__main__":
    main()
