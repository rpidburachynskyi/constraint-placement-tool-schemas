"""Baseline: an LLM rewrites a tool schema, moving constraints stated in descriptions into JSON Schema keywords.

The prompt asks for the same thing the deterministic repairer does and names the same five constraint kinds; it does
not see the annotation guidelines or any ground truth. Results are cached per function in cache/llmfix/.

    python -m src.llmfix intrinsic   # type-level precision/recall vs the round-3 annotator majority (recall_v4 sample)
    python -m src.llmfix functions   # rewrite every target function of prose-sourced main items (downstream run)
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import copy
import hashlib
import json
import os
import sys

from jsonschema import Draft202012Validator

from src.bfcl_data import function_to_json_schema
from src.run import call, entries

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE = os.path.join(ROOT, "cache", "llmfix")
MODEL, PROVIDER = "openai/gpt-5-mini", "OpenAI"
KW_TYPES = {"enum": "enum", "items.enum": "enum", "format": "format", "pattern": "format", "minimum": "range",
            "maximum": "range", "exclusiveMinimum": "range", "exclusiveMaximum": "range", "minLength": "range",
            "maxLength": "range", "minItems": "range", "maxItems": "range", "items.minimum": "range",
            "items.maximum": "range", "items.exclusiveMinimum": "range", "default": "default"}

PROMPT = """You maintain JSON Schemas of tools that an LLM agent calls. Below is the `parameters` schema of one tool.
Some constraints on parameter values are stated only in the natural-language descriptions. Rewrite the schema so
that every constraint the descriptions state unconditionally is also expressed as a JSON Schema (Draft 2020-12)
keyword: `enum` for a closed list of allowed values, `format` (date, date-time, email, uuid) or `pattern` for a
required format, `minimum`/`maximum`/`exclusiveMinimum`/`minLength`/`maxLength`/`minItems`/`maxItems` for ranges,
`default` for a stated default value, and the `required` list for parameters the description says are required.
Do not add a constraint the descriptions do not state; examples ("e.g.", "such as") and conditional rules are not
constraints. Keep every description, property name and existing keyword unchanged.
Return only the full rewritten `parameters` JSON object, with no commentary.

```json
{schema}
```"""


def _key(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]


def rewrite(params: dict, api_key: str) -> dict:
    """Return {"params": rewritten or None, "status": ..., "cost": ...}, cached."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, _key(params) + ".json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    body = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT.format(schema=json.dumps(params, indent=1))}],
            "reasoning": {"effort": "low"}, "max_tokens": 8192, "usage": {"include": True},
            "provider": {"order": [PROVIDER], "allow_fallbacks": False}}
    r = call(body, api_key)
    out = {"model": MODEL, "params": None, "status": "ok", "cost": (r.get("usage") or {}).get("cost") or 0.0}
    if "_error" in r:
        out["status"] = "api_error: " + r["_error"][:200]
    else:
        text = (r["choices"][0]["message"].get("content") or "").strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        try:
            new = json.loads(text)
            Draft202012Validator.check_schema(new)
            if set((new.get("properties") or {})) != set((params.get("properties") or {})):
                out["status"] = "property_set_changed"
            else:
                out["params"] = new
        except Exception as ex:  # noqa: BLE001
            out["status"] = f"invalid: {type(ex).__name__}"
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def added_types(old: dict, new: dict, required_before: bool, required_after: bool) -> set:
    types = set()
    for k, t in KW_TYPES.items():
        if k.startswith("items."):
            sub = k.split(".", 1)[1]
            o = (old.get("items") or {}).get(sub) if isinstance(old.get("items"), dict) else None
            n = (new.get("items") or {}).get(sub) if isinstance(new.get("items"), dict) else None
        else:
            o, n = old.get(k), new.get(k)
        if n is not None and o is None:
            types.add(t)
    if required_after and not required_before:
        types.add("required")
    return types


def _gold(version: str = "v4") -> dict:
    raw = json.load(open(os.path.join(ROOT, "annotation", f"annotations_raw_{version}.json"), encoding="utf-8"))
    votes = collections.defaultdict(lambda: collections.Counter())
    for chunk in raw:
        if chunk["task"] != "R":
            continue
        for it in chunk["items"]:
            for t in {c["type"] for c in it["constraints"]}:
                votes[it["item"]][t] += 1
            votes[it["item"]]  # touch
    return {i: {t for t, n in c.items() if n >= 2} for i, c in votes.items()}


def intrinsic() -> dict:
    api_key = os.environ["OPENROUTER_API_KEY"]
    sample = [json.loads(l) for l in open(os.path.join(ROOT, "results", "recall_v4_sample.jsonl"), encoding="utf-8")]
    strata = json.load(open(os.path.join(ROOT, "results", "recall_v4_strata.json"), encoding="utf-8"))
    gold = _gold()

    def one(it):
        node = dict(it["schema"], description=it["description"])
        params = {"type": "object", "properties": {it["param"]: node}}
        if it["required_in_schema"]:
            params["required"] = [it["param"]]
        res = rewrite(params, api_key)
        if res["params"] is None:
            return it["item"], set(), res["status"]
        new = res["params"]["properties"][it["param"]]
        req_after = it["param"] in (res["params"].get("required") or [])
        return it["item"], added_types(node, new, it["required_in_schema"], req_after), res["status"]

    with cf.ThreadPoolExecutor(12) as ex:
        llm = {i: (t, s) for i, t, s in ex.map(one, sample)}
    systems = {"deterministic (v4)": {it["item"]: {KW_TYPES.get(k, "required" if k == "required" else k)
                                                   for k in it["proposed"]} for it in sample},
               "llm (" + MODEL + ")": {i: t for i, (t, _) in llm.items()}}
    report = {"statuses": dict(collections.Counter(s for _, s in llm.values())), "systems": {}}
    for name, pred in systems.items():
        per = {}
        for corpus in ("bfcl", "automatelab"):
            tp = fp = fn = 0.0
            for it in sample:
                if it["corpus"] != corpus:
                    continue
                n_stratum = strata[corpus][it["stratum"]]
                n_sample = sum(1 for x in sample if x["corpus"] == corpus and x["stratum"] == it["stratum"])
                w = n_stratum / n_sample
                g, p = gold.get(it["item"], set()), pred[it["item"]]
                tp += w * len(g & p)
                fp += w * len(p - g)
                fn += w * len(g - p)
            per[corpus] = {"precision_est": round(tp / (tp + fp), 4) if tp + fp else None,
                           "recall_est": round(tp / (tp + fn), 4) if tp + fn else None}
        report["systems"][name] = per
    report["cost"] = round(sum(json.load(open(os.path.join(CACHE, f), encoding="utf-8"))["cost"]
                               for f in os.listdir(CACHE)), 4)
    return report


def functions(item_ids: list[str]) -> dict:
    api_key = os.environ["OPENROUTER_API_KEY"]
    pool = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results", "pool.jsonl"), encoding="utf-8")}
    funcs = {}
    for i in item_ids:
        it = pool[i]
        raw = next(f for f in entries()[it["task_id"]]["function"] if f["name"] == it["function"])
        params = function_to_json_schema(raw)["parameters"]
        funcs[_key(params)] = params
    with cf.ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda p: rewrite(p, api_key), funcs.values()))
    return {"functions": len(funcs), "statuses": dict(collections.Counter(r["status"] for r in res)),
            "cost": round(sum(r["cost"] for r in res), 4)}


def fixed_params(params: dict) -> dict | None:
    path = os.path.join(CACHE, _key(params) + ".json")
    if not os.path.exists(path):
        return None
    return copy.deepcopy(json.load(open(path, encoding="utf-8"))["params"])


if __name__ == "__main__":
    if sys.argv[1] == "intrinsic":
        rep = intrinsic()
        json.dump(rep, open(os.path.join(ROOT, "results", "llmfix_intrinsic.json"), "w"), ensure_ascii=False, indent=1)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    else:
        ids = json.load(open(os.path.join(ROOT, "results", "repair_items.json")))
        print(json.dumps(functions(ids), indent=1))
