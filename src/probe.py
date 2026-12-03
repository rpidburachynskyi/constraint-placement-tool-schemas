"""Keyword-transmission probes: does a schema keyword reach the model through OpenRouter and the provider?

Each probe has a constraint that exists ONLY as a keyword (the description and the user message say nothing about the
value), and only one value satisfies it, so a model that sees the keyword can produce that value and a model that does
not see it can only guess. A second check counts calls whose arguments are not valid JSON objects (provider parser
failures such as '{"check_in": "2{}"}').

    OPENROUTER_API_KEY=... python -m src.probe model:Provider [model:Provider ...]
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys

from src.run import call

USER = "Call the tool now. Pick the value yourself; it must satisfy the tool's schema."
PROBES = {
    "enum": {"type": "string", "description": "An access code.", "enum": ["ZXQ-417"]},
    "pattern": {"type": "string", "description": "An access code.", "pattern": "^KJ-[0-9]{2}-QQ$"},
    "range": {"type": "integer", "description": "A slot number.", "minimum": 7341, "maximum": 7341},
    "const_items": {"type": "array", "description": "Slot numbers.", "items": {"type": "integer", "enum": [913]},
                    "minItems": 3, "maxItems": 3},
}
OK = {
    "enum": lambda v: v == "ZXQ-417",
    "pattern": lambda v: isinstance(v, str) and len(v) == 8 and v.startswith("KJ-") and v.endswith("-QQ") and v[3:5].isdigit(),
    "range": lambda v: v == 7341,
    "const_items": lambda v: v == [913, 913, 913],
}
REPS = 5


def probe(model_spec: str) -> dict:
    model, _, provider = model_spec.partition(":")
    key = os.environ["OPENROUTER_API_KEY"]
    out = {}

    def one(args):
        name, rep = args
        tool = {"type": "function", "function": {"name": "submit", "description": "Submit a value.",
                "parameters": {"type": "object", "properties": {"value": PROBES[name]}, "required": ["value"]}}}
        body = {"model": model, "messages": [{"role": "user", "content": USER}], "tools": [tool],
                "tool_choice": "required", "max_tokens": 2048, "usage": {"include": True}}
        if provider:
            body["provider"] = {"order": [provider], "allow_fallbacks": False}
        r = call(body, key)
        if "_error" in r:
            return name, "error", r["_error"][:120], 0.0
        tc = (r["choices"][0]["message"].get("tool_calls") or [])
        cost = (r.get("usage") or {}).get("cost") or 0.0
        if not tc:
            return name, "no_call", (r["choices"][0]["message"].get("content") or "")[:80], cost
        try:
            v = json.loads(tc[0]["function"]["arguments"])["value"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return name, "bad_json", tc[0]["function"]["arguments"][:80], cost
        return name, "ok" if OK[name](v) else "wrong", json.dumps(v)[:60], cost

    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, [(n, r) for n in PROBES for r in range(REPS)]))
    for name, status, val, cost in res:
        d = out.setdefault(name, {"ok": 0, "wrong": 0, "bad_json": 0, "no_call": 0, "error": 0, "examples": []})
        d[status] += 1
        if status != "ok" and len(d["examples"]) < 2:
            d["examples"].append(val)
    out["_cost"] = round(sum(r[3] for r in res), 6)
    return out


if __name__ == "__main__":
    report = {m: probe(m) for m in sys.argv[1:]}
    path = os.path.join(os.path.dirname(__file__), "..", "results", "probe_transmission.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(report)
    json.dump(old, open(path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
