"""Draw evaluation samples for extractor v2 and write blind annotation packets.

Every sample excludes parameters that appeared in any earlier sample (dev, test, final v1, recall v1), so the
rules were never tuned on them. Packets in annotation/ hold only what an annotator needs (no extractor labels for
the recall task; the proposed keywords for the precision task, since that is what is being judged).

Usage: .venv/bin/python -m src.eval_samples
"""

from __future__ import annotations

import json
import os
import random
import sys

from src.bfcl_data import iter_params
from src.census import HERE, automatelab_tools, bfcl_tools, extracted_types, schema_has
from src.extract import extract

PREVIOUS = ["precision_dev_sample.jsonl", "precision_test_sample.jsonl", "precision_final_sample.jsonl",
            "recall_sample.jsonl", "precision_v2_sample.jsonl", "recall_v2_sample.jsonl", "precision_v3_sample.jsonl",
            "recall_v3_sample.jsonl"]
SEEDS = {"v2": 3001, "v3": 3101, "v4": 3201}


def _node_view(node: dict) -> dict:
    return {k: v for k, v in node.items() if k not in ("description", "properties")}


def main(version: str = "v2"):
    seen = set()
    for name in PREVIOUS:
        path = os.path.join(HERE, "results", name)
        if version in name or not os.path.exists(path):
            continue
        seen |= {(r["tool"], r["param"]) for r in map(json.loads, open(path))}
    rng = random.Random(SEEDS[version])
    prec, rec = [], []
    for corpus, gen in [("bfcl", bfcl_tools()), ("automatelab", automatelab_tools())]:
        s1, s2, s3 = [], [], []
        for tid, schema in gen:
            for path, node, is_req in iter_params(schema):
                if not isinstance(node, dict) or not node.get("description") or (tid, path) in seen:
                    continue
                ex = extract(path.split(".")[-1], node, is_req)
                row = {"corpus": corpus, "tool": tid, "param": path, "required_in_schema": is_req,
                       "schema": _node_view(node), "description": node["description"],
                       "proposed": dict(ex.keywords, **({"required": True} if ex.required else {}))}
                got = extracted_types(ex)
                if got:
                    s1.append(row)
                elif {t for t in ex.cues if not schema_has(t, node, is_req)}:
                    s2.append(row)
                else:
                    s3.append(row)
        prec += rng.sample(s1, 100)
        rec += [dict(r, stratum="S2") for r in rng.sample(s2, 60)] + [dict(r, stratum="S3") for r in rng.sample(s3, 60)]
        print(corpus, len(s1), len(s2), len(s3))
    for i, r in enumerate(prec):
        r["item"] = f"P{i:03d}"
    for i, r in enumerate(rec):
        r["item"] = f"R{i:03d}"
    os.makedirs(os.path.join(HERE, "annotation"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"precision_{version}_sample.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in prec)
    with open(os.path.join(HERE, "results", f"recall_{version}_sample.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rec)
    # blind packets
    with open(os.path.join(HERE, "annotation", f"packet_precision_{version}.jsonl"), "w") as f:
        for r in prec:
            f.write(json.dumps({k: r[k] for k in ("item", "param", "required_in_schema", "schema", "description", "proposed")},
                               ensure_ascii=False) + "\n")
    with open(os.path.join(HERE, "annotation", f"packet_recall_{version}.jsonl"), "w") as f:
        for r in rec:
            f.write(json.dumps({k: r[k] for k in ("item", "param", "required_in_schema", "schema", "description")},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2")
