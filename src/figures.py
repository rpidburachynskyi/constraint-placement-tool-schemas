"""Black-and-white figures of the article, from results/*.json only.

    python -m src.figures en   -> figures/fig{1..4}_en.png
    python -m src.figures uk   -> figures/fig{1..4}_uk.png
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "figures")
MODELS = [("qwen3-14b", "Qwen3-14B"), ("gpt-5-nano", "GPT-5 nano"), ("gpt-5-mini", "GPT-5 mini"),
          ("claude-haiku-5.5", "Claude Haiku 5.5"), ("gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite"),
          ("mistral-small-3.2", "Mistral Small 3.2"), ("gpt-oss-20b", "gpt-oss-20b"), ("gemma-3-27b", "Gemma 3 27B")]
CONDS = ["KW", "PROSE", "BOTH", "NONE"]
HATCH = {"KW": "", "PROSE": "///", "BOTH": "xxx", "NONE": ".."}
FILL = {"KW": "0.25", "PROSE": "white", "BOTH": "0.8", "NONE": "white"}
T = {"en": {"diff": "Difference, percentage points", "share": "Share of compliant arguments", "enum": "enum", "date": "format\n(date, date-time, uuid)",
            "pattern": "pattern", "range": "range", "gem": "Gemini 2.5 Flash-Lite", "rest": "Mean of the other seven models",
            "prec": "Precision", "rec": "Recall", "det": "Deterministic repairer", "llm": "LLM rewriter", "bfcl": "BFCL", "mcp": "MCP catalog"},
     "uk": {"diff": "Різниця, відсоткові пункти", "share": "Частка аргументів, що відповідають обмеженню", "enum": "enum", "date": "format\n(date, date-time, uuid)",
            "pattern": "pattern", "range": "діапазон", "gem": "Gemini 2.5 Flash-Lite", "rest": "Середнє інших семи моделей",
            "prec": "Точність", "rec": "Повнота", "det": "Детермінований виправлювач", "llm": "LLM-переписувач", "bfcl": "BFCL", "mcp": "каталог MCP"}}


def load(name: str) -> dict:
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6, "savefig.dpi": 300})


def fig1(t: dict, lang: str) -> None:
    """Per-model contrasts with 95 % bootstrap intervals, 676 core items."""
    main = load("analysis_main.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.1), sharey=True)
    for ax, key in zip(axes, ("KW-NONE", "PROSE-NONE", "KW-PROSE")):
        for y, (m, _) in enumerate(reversed(MODELS)):
            c = main[f"main_{m}"]["groups"]["main (format+range+enum)"]["contrasts"][key]
            lo, hi = c["ci95"][0] * 100, c["ci95"][1] * 100
            ax.plot([lo, hi], [y, y], color="black", lw=1)
            ax.plot(c["diff"] * 100, y, "o", color="black", ms=4)
        ax.axvline(0, color="0.5", lw=0.8, ls="--")
        ax.set_title(key.replace("-", " − "), fontsize=10)
        ax.set_xlim(-10, 25)
        ax.set_xlabel(t["diff"])
    axes[0].set_yticks(range(len(MODELS)), [n for _, n in reversed(MODELS)])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig1_{lang}.png"))


def _bars(ax, groups: list[tuple[str, dict]]) -> None:
    w = 0.2
    for k, c in enumerate(CONDS):
        xs = [i + (k - 1.5) * w for i in range(len(groups))]
        ax.bar(xs, [g[1][c] for g in groups], w, color=FILL[c], hatch=HATCH[c], edgecolor="black", lw=0.6, label=c)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(0, 1)


def fig2(t: dict, lang: str) -> None:
    """Panel mean by constraint kind."""
    p = load("analysis_more.json")["pooled"]
    groups = [(t["enum"], p["enum"]["rate"]), (t["date"], p["format/format"]["rate"]), (t["pattern"], p["format/pattern"]["rate"]),
              (t["range"], p["range"]["rate"])]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    _bars(ax, groups)
    ax.set_ylabel(t["share"])
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig2_{lang}.png"))


def rates(kk: dict) -> dict:
    return {"KW": kk["KW-NONE"]["rate_a"], "NONE": kk["KW-NONE"]["rate_b"], "PROSE": kk["KW-PROSE"]["rate_b"], "BOTH": kk["BOTH-KW"]["rate_a"]}


def fig3(t: dict, lang: str) -> None:
    """`pattern` items: the delivery failure against the rest of the panel."""
    k = load("analysis_more.json")["keyword_kind"]
    gem = rates(k["gemini-2.5-flash-lite"]["pattern"])
    others = [rates(k[m]["pattern"]) for m, _ in MODELS if m != "gemini-2.5-flash-lite"]
    rest = {c: sum(o[c] for o in others) / len(others) for c in CONDS}
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    _bars(ax, [(t["gem"], gem), (t["rest"], rest)])
    ax.set_ylabel(t["share"])
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig3_{lang}.png"))


def fig4(t: dict, lang: str) -> None:
    """Precision and recall of both repair systems, stratum-weighted."""
    e = load("final_ci.json")["systems"]
    det, llm = e["deterministic"]["type"], e["llm"]["type"]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for sysname, s, mk in ((t["det"], det, "o"), (t["llm"], llm, "s")):
        for corpus, face, tag in (("bfcl", "black", t["bfcl"]), ("automatelab", "white", t["mcp"])):
            c = s[corpus]
            ax.errorbar(c["recall"], c["precision"], xerr=[[c["recall"] - c["recall_ci95"][0]], [c["recall_ci95"][1] - c["recall"]]],
                        yerr=[[c["precision"] - c["precision_ci95"][0]], [c["precision_ci95"][1] - c["precision"]]], fmt=mk, mfc=face, mec="black",
                        ecolor="0.45", elinewidth=0.7, ms=7, label=f"{sysname}, {tag}")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0.3, 1.05)
    ax.set_xlabel(t["rec"])
    ax.set_ylabel(t["prec"])
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig4_{lang}.png"))


if __name__ == "__main__":
    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    os.makedirs(OUT, exist_ok=True)
    style()
    for f in (fig1, fig2, fig3, fig4):
        f(T[lang], lang)
    print("ok", lang)
