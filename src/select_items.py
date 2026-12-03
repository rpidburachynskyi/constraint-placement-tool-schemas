"""Choose experiment items from the pool: stratified by (constraint type, source), at most one item per task.

    python -m src.select_items pilot   -> results/pilot_items.json
    python -m src.select_items main    -> results/main_items.json   (excludes every task used in the pilot)
"""

from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
PLANS = {
    "pilot": {"seed": 4001, "quota": {"format/prose": 12, "range/prose": 8, "enum/schema": 6, "enum/prose": 4,
                                      "default/schema": 3, "default/prose": 3, "required/schema": 4}},
    # main: everything prose-sourced that remains (format, range, enum are small strata), schema-sourced capped
    "main": {"seed": 4101, "quota": {"format/prose": None, "format/schema": None, "range/prose": None,
                                     "range/schema": None, "enum/prose": None, "enum/schema": 380,
                                     "default/schema": 60, "default/prose": 120, "required/schema": 150}},
}


def select(plan: str) -> list[str]:
    cfg = PLANS[plan]
    rng = random.Random(cfg["seed"])
    with open(os.path.join(ROOT, "results", "pool.jsonl"), encoding="utf-8") as f:
        pool = [json.loads(l) for l in f]
    used = set()
    if plan == "main":
        pilot = set(json.load(open(os.path.join(ROOT, "results", "pilot_items.json"))))
        used = {i.split("::")[0] for i in pilot}
    chosen = []
    # rarest strata first, so a task is not taken by a large stratum before a small one needs it
    strata = sorted(cfg["quota"], key=lambda s: sum(1 for it in pool if f"{it['ctype']}/{it['source']}" == s))
    for s in strata:
        cands = [it for it in pool if f"{it['ctype']}/{it['source']}" == s]
        rng.shuffle(cands)
        n = cfg["quota"][s]
        taken = 0
        for it in cands:
            if n is not None and taken >= n:
                break
            if it["task_id"] in used:
                continue
            used.add(it["task_id"])
            chosen.append(it["id"])
            taken += 1
    return sorted(chosen)


if __name__ == "__main__":
    plan = sys.argv[1]
    ids = select(plan)
    json.dump(ids, open(os.path.join(ROOT, "results", f"{plan}_items.json"), "w"), indent=0)
    import collections
    print(len(ids), collections.Counter("/".join(i.split("::")[3:4]) for i in ids))
