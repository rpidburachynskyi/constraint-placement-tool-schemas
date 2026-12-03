"""Census of enum values that do not validate against the parameter's own declared type (BFCL v4, converted).

OpenAI strict mode rejects such a tool outright ("enum value ... does not validate"); plain mode passes it silently.

    python -m src.enum_type_census   -> results/enum_type_census.json
"""

from __future__ import annotations

import json
import os

from jsonschema import Draft202012Validator

from src.bfcl_data import function_to_json_schema, iter_params, load_all

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main() -> dict:
    funcs, bad_funcs, params, bad_params, tasks_bad, examples = set(), set(), 0, 0, set(), []
    for e in load_all():
        for raw in e["function"]:
            f = function_to_json_schema(raw)
            key = json.dumps(f, sort_keys=True)
            funcs.add(key)
            for path, node, _ in iter_params(f["parameters"]):
                for n in (node, node.get("items") if isinstance(node.get("items"), dict) else None):
                    if not n or "enum" not in n or "type" not in n:
                        continue
                    v = Draft202012Validator({"type": n["type"]})
                    wrong = [x for x in n["enum"] if not v.is_valid(x)]
                    if wrong:
                        tasks_bad.add(e["id"])
                        if key not in bad_funcs:
                            bad_params += 1
                            if len(examples) < 10:
                                examples.append({"function": raw["name"], "param": path, "type": n["type"], "bad": wrong[:4]})
                        bad_funcs.add(key)
            params += 1
    out = {"unique_functions": len(funcs), "functions_with_enum_type_conflict": len(bad_funcs),
           "tasks_affected": len(tasks_bad), "examples": examples}
    json.dump(out, open(os.path.join(ROOT, "results", "enum_type_census.json"), "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
