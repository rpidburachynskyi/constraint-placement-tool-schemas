"""Query models through OpenRouter on pool items under each condition, with a resumable on-disk cache.

One request = one BFCL task in which exactly one parameter of one function is replaced by its condition node;
every other function and parameter stays as converted from BFCL. The prompt is the task's own messages (BFCL FC mode
adds no system prompt). Responses are appended to cache/runs/<run>.jsonl; a rerun skips keys already there.

    OPENROUTER_API_KEY=... python -m src.run --run pilot --items results/pilot_items.json \
        --model qwen/qwen3-14b:Provider --reps 3 --mode plain
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from src.bfcl_data import function_to_json_schema, load_all
from src.operators import CONDITIONS, build_conditions
from src.repair import repair


def llmfix_params(params):
    from src.llmfix import fixed_params  # local import: llmfix imports this module
    return fixed_params(params)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RUNS = os.path.join(ROOT, "cache", "runs")
URL = "https://openrouter.ai/api/v1/chat/completions"
_ENTRIES = None
_lock = threading.Lock()


def entries() -> dict:
    global _ENTRIES
    if _ENTRIES is None:
        _ENTRIES = {e["id"]: e for e in load_all()}
    return _ENTRIES


def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:64]


def build_tools(item: dict, cond: str) -> tuple[list[dict], dict]:
    """Tools for the item's task under `cond`, and the map from sent names back to BFCL names."""
    e = entries()[item["task_id"]]
    tools, names = [], {}
    for raw in e["function"]:
        f = function_to_json_schema(raw)
        if raw["name"] == item["function"] and cond in ("REPAIRED", "LLMFIX"):
            # whole-function repair, as a tool author would apply it (stage 6)
            if cond == "REPAIRED":
                f["parameters"], _ = repair(f["parameters"])
            else:
                fixed = llmfix_params(f["parameters"])
                if fixed is not None:  # an unusable rewrite leaves the schema as it was (logged in cache/llmfix)
                    f["parameters"] = fixed
        elif raw["name"] == item["function"]:
            params = f["parameters"]
            req = list(params.get("required", []) or [])
            built = build_conditions(item["param"], params["properties"][item["param"]], item["param"] in req, item["ctype"])
            node, is_req = built["conditions"][cond]
            params["properties"][item["param"]] = node
            if not is_req:
                req = [r for r in req if r != item["param"]]
            elif item["param"] not in req:
                req.append(item["param"])  # keep the original order when the parameter was already required
            if req:
                params["required"] = req
            else:
                params.pop("required", None)
        n = safe_name(raw["name"])
        names[n] = raw["name"]
        tools.append({"type": "function", "function": {"name": n, "description": f.get("description", ""),
                                                       "parameters": f["parameters"]}})
    return tools, names


STRICT_UNSUPPORTED = ("default",)


def to_strict(node: dict) -> dict:
    """OpenAI Structured Outputs form: every object closed and fully required, optional fields nullable, unsupported
    keywords dropped. Applied to the KW/PROSE/... node alike, so plain-vs-strict compares the same schema."""
    node = copy.deepcopy(node)
    for k in STRICT_UNSUPPORTED:
        node.pop(k, None)
    if node.get("type") == "object" or "properties" in node:
        props = node.get("properties") or {}
        req = set(node.get("required") or [])
        for name, sub in list(props.items()):
            sub = to_strict(sub)
            if name not in req:
                t = sub.get("type")
                if isinstance(t, str):
                    sub["type"] = [t, "null"]
                    if "enum" in sub:
                        sub["enum"] = list(sub["enum"]) + [None]
                elif isinstance(t, list) and "null" not in t:
                    sub["type"] = t + ["null"]
            props[name] = sub
        node["properties"] = props
        node["required"] = list(props)
        node["additionalProperties"] = False
    if isinstance(node.get("items"), dict):
        node["items"] = to_strict(node["items"])
    return node


def messages(item: dict) -> list[dict]:
    return copy.deepcopy(entries()[item["task_id"]]["question"][0])


def key_of(model: str, provider: str, item_id: str, cond: str, rep: int, mode: str) -> str:
    return hashlib.sha256(f"{model}|{provider}|{item_id}|{cond}|{rep}|{mode}".encode()).hexdigest()[:20]


def call(body: dict, api_key: str, retries: int = 6) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries):
        req = urllib.request.Request(URL, data=data, headers={"Authorization": "Bearer " + api_key,
                                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            if "error" in d and "choices" not in d:
                raise RuntimeError(json.dumps(d["error"])[:300])
            return d
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as ex:
            code = getattr(ex, "code", None)
            if code in (400, 401, 402, 403, 404) or attempt == retries - 1:
                body_txt = ex.read()[:300].decode(errors="replace") if hasattr(ex, "read") else str(ex)[:300]
                return {"_error": f"{code}: {body_txt}"}
            time.sleep(min(60, 2 ** attempt * 2))
    return {"_error": "retries exhausted"}


def load_done(path: str) -> set:
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "_error" not in r["response"]:
                done.add(r["key"])
    return done


def run(run_name: str, items: list[dict], model_spec: str, reps: int, mode: str, conds: list[str],
        workers: int, temperature: float | None, max_tokens: int, budget_usd: float, reasoning: dict | None) -> dict:
    model, _, provider = model_spec.partition(":")
    api_key = os.environ["OPENROUTER_API_KEY"]
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"{run_name}.jsonl")
    done = load_done(path)
    jobs = [(it, c, r) for it in items for c in conds for r in range(reps)
            if key_of(model, provider, it["id"], c, r, mode) not in done]
    spent = [0.0]
    stats = {"jobs": len(jobs), "errors": 0, "cost": 0.0}

    def one(job):
        it, cond, rep = job
        if spent[0] >= budget_usd:
            return
        tools, names = build_tools(it, cond)
        if mode in ("strict", "strictT-plain"):
            for t in tools:
                t["function"]["parameters"] = to_strict(t["function"]["parameters"])
                t["function"]["strict"] = mode == "strict"
        body = {"model": model, "messages": messages(it), "tools": tools, "max_tokens": max_tokens, "usage": {"include": True}}
        if temperature is not None:
            body["temperature"] = temperature
        if reasoning is not None:
            body["reasoning"] = reasoning
        if provider:
            body["provider"] = {"order": [provider], "allow_fallbacks": False}
        resp = call(body, api_key)
        cost = (resp.get("usage") or {}).get("cost") or 0.0
        msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
        rec = {"key": key_of(model, provider, it["id"], cond, rep, mode), "item": it["id"], "cond": cond, "rep": rep,
               "model": model, "provider_req": provider, "mode": mode, "temperature": temperature,
               "names": names, "response": {"_error": resp["_error"]} if "_error" in resp else {
                   "provider": resp.get("provider"), "model": resp.get("model"),
                   "tool_calls": msg.get("tool_calls"), "content": msg.get("content"),
                   "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"),
                   "usage": resp.get("usage")},
               "t": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with _lock:
            spent[0] += cost
            stats["cost"] = spent[0]
            if "_error" in resp:
                stats["errors"] += 1
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True, help="JSON list of pool item ids or a pool-format jsonl")
    ap.add_argument("--model", required=True, help="openrouter model id, optionally ':Provider' to pin")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--mode", default="plain", choices=["plain", "strict", "strictT-plain"])
    ap.add_argument("--conds", default=",".join(CONDITIONS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--budget", type=float, default=5.0, help="stop issuing new requests above this spend, USD")
    ap.add_argument("--reasoning", default=None, help='JSON for the OpenRouter "reasoning" field')
    a = ap.parse_args()
    pool = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results", "pool.jsonl"), encoding="utf-8")}
    ids = json.load(open(a.items, encoding="utf-8"))
    items = [pool[i] for i in ids]
    st = run(a.run, items, a.model, a.reps, a.mode, a.conds.split(","), a.workers, a.temperature, a.max_tokens,
             a.budget, json.loads(a.reasoning) if a.reasoning else None)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
