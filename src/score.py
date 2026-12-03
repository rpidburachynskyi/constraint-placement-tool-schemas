"""Score cached responses.

Per response:
  parsed        every tool call has a JSON-object argument string
  ast_valid     BFCL's own AST checker on the whole task (lenient ground truth, see README)
  target_called the model called the manipulated function at least once
  primary       the pre-registered outcome for the item's constraint type (prereg.md):
                  enum / format / range -> the function is called, and in every call the parameter's value satisfies the
                                           KW node, or the parameter is omitted where the ground truth allows omission
                  required              -> the parameter is present in every call to the function
                  default               -> the parameter is omitted or equals the default in every call
  gt_match      every value of the parameter matches one ground-truth alternative (BFCL string normalisation)

    python -m src.score <run> [<run> ...]   -> results/scores_<run>.jsonl
"""

from __future__ import annotations

import functools
import json
import os
import sys

from jsonschema import Draft202012Validator

from src.bfcl_ast import check, standardize_string
from src.operators import build_conditions
from src.bfcl_data import function_to_json_schema
from src.repair import FORMAT_CHECKER
from src.run import RUNS, entries

ROOT = os.path.join(os.path.dirname(__file__), "..")


@functools.lru_cache(maxsize=None)
def _pool() -> dict:
    with open(os.path.join(ROOT, "results", "pool.jsonl"), encoding="utf-8") as f:
        return {json.loads(l)["id"]: json.loads(l) for l in f}


@functools.lru_cache(maxsize=None)
def _kw_validator(item_id: str):
    it = _pool()[item_id]
    e = entries()[it["task_id"]]
    raw = next(f for f in e["function"] if f["name"] == it["function"])
    params = function_to_json_schema(raw)["parameters"]
    node = params["properties"][it["param"]]
    built = build_conditions(it["param"], node, it["param"] in (params.get("required") or []), it["ctype"])
    kw_node = dict(built["conditions"]["KW"][0])
    kw_node.pop("description", None)
    kw_node.pop("default", None) if it["ctype"] != "default" else None
    return Draft202012Validator(kw_node, format_checker=FORMAT_CHECKER), built["keywords"]


def parse_calls(rec: dict) -> tuple[list[dict] | None, bool]:
    tcs = rec["response"].get("tool_calls") or []
    out, ok = [], True
    for tc in tcs:
        fn = tc.get("function") or {}
        name = rec["names"].get(fn.get("name"), fn.get("name"))
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except (ValueError, json.JSONDecodeError):
            ok = False
            continue
        out.append({name: args})
    return out, ok


def _match(value, alternatives) -> bool:
    for a in alternatives:
        if a == "":
            continue
        if isinstance(a, str) and isinstance(value, str):
            if standardize_string(a) == standardize_string(value):
                return True
        elif a == value or (isinstance(a, (int, float)) and isinstance(value, (int, float)) and float(a) == float(value)
                            and not isinstance(value, bool)):
            return True
    return False


def score(rec: dict) -> dict:
    it = _pool()[rec["item"]]
    e = entries()[it["task_id"]]
    calls, parsed = parse_calls(rec)
    target = [c[it["function"]] for c in calls if it["function"] in c]
    out = {"key": rec["key"], "item": rec["item"], "task_id": it["task_id"], "ctype": it["ctype"], "source": it["source"],
           "category": it["category"], "cond": rec["cond"], "rep": rec["rep"], "model": rec["model"], "mode": rec["mode"],
           "provider": rec["response"].get("provider"), "error": "_error" in rec["response"],
           "n_calls": len(calls), "parsed": parsed, "target_called": bool(target)}
    if out["error"]:
        return out
    try:
        out["ast_valid"] = bool(check(e["function"], calls, e["ground_truth"], it["category"])["valid"]) if calls else False
    except Exception:  # noqa: BLE001  the checker raises on some malformed outputs
        out["ast_valid"] = False
    validator, kw = _kw_validator(rec["item"])
    values = [c.get(it["param"], _MISSING) for c in target]
    if rec["mode"].startswith("strict"):
        values = [_MISSING if v is None else v for v in values]  # strict form makes optional fields nullable
    present = bool(target) and all(v is not _MISSING for v in values)
    gt_alts = [alt for g in e["ground_truth"] if it["function"] in g for alt in [g[it["function"]].get(it["param"], [""])]]
    may_omit = all("" in alts for alts in gt_alts)
    if it["ctype"] in ("enum", "format", "range"):
        out["primary"] = bool(target) and all((v is _MISSING and may_omit) or (v is not _MISSING and validator.is_valid(v))
                                              for v in values)
        given = [v for v in values if v is not _MISSING]
        out["valid_given_present"] = all(validator.is_valid(v) for v in given) if given else None
    elif it["ctype"] == "required":
        out["primary"] = present
    else:
        d = kw["default"]
        out["primary"] = bool(target) and all(v is _MISSING or v == d for v in values)
        out["omitted"] = bool(target) and all(v is _MISSING for v in values)
    out["present"] = present
    out["gt_match"] = present and all(any(_match(v, alts) for alts in gt_alts) for v in values)
    out["values"] = [v if v is not _MISSING else "<missing>" for v in values][:4]
    return out


_MISSING = object()


def main(runs: list[str]) -> None:
    for run in runs:
        src = os.path.join(RUNS, f"{run}.jsonl")
        dst = os.path.join(ROOT, "results", f"scores_{run}.jsonl")
        latest = {}
        with open(src, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["key"] not in latest or "_error" in latest[r["key"]]["response"]:
                    latest[r["key"]] = r
        with open(dst, "w", encoding="utf-8") as f:
            for r in latest.values():
                f.write(json.dumps(score(r), ensure_ascii=False, default=str) + "\n")
        print(run, len(latest), "->", dst)


if __name__ == "__main__":
    main(sys.argv[1:])
