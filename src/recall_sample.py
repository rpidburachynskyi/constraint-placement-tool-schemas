"""Stratified sample for estimating the extractor's recall.

Strata over parameters with a non-empty description, per corpus:
  S1 extracted   — the extractor added at least one keyword (precision sample covers it);
  S2 cue_only    — a constraint cue fired but nothing was extracted;
  S3 no_cue      — nothing fired.
False negatives can only live in S2 and S3, so those are sampled (seed 2029) and hand-labelled; recall is
estimated by weighting each stratum's miss rate with the stratum size.

Usage: .venv/bin/python -m src.recall_sample
"""

from __future__ import annotations

import json
import os
import random

from src.bfcl_data import iter_params
from src.census import HERE, automatelab_tools, bfcl_tools, extracted_types, schema_has, TYPES
from src.extract import extract

N_PER_STRATUM = 60


def main():
    random.seed(2029)
    sizes = {}
    sample = []
    for name, gen in [("bfcl", bfcl_tools()), ("automatelab", automatelab_tools())]:
        strata = {"S1": [], "S2": [], "S3": []}
        for tid, schema in gen:
            for path, node, is_req in iter_params(schema):
                if not isinstance(node, dict) or not node.get("description"):
                    continue
                ex = extract(path.split(".")[-1], node, is_req)
                got = extracted_types(ex)
                missing_cues = {t for t in ex.cues if not schema_has(t, node, is_req)}
                row = {"corpus": name, "tool": tid, "param": path, "type": node.get("type"),
                       "schema_keywords": sorted(k for k in node if k not in ("description", "type", "title")),
                       "required": is_req, "description": node["description"], "extracted": ex.keywords,
                       "cues": sorted(missing_cues)}
                if got:
                    strata["S1"].append(row)
                elif missing_cues:
                    strata["S2"].append(row)
                else:
                    strata["S3"].append(row)
        sizes[name] = {k: len(v) for k, v in strata.items()}
        for s in ("S2", "S3"):
            for r in random.sample(strata[s], N_PER_STRATUM):
                sample.append({"stratum": s, **r})
    with open(os.path.join(HERE, "results", "recall_sample.jsonl"), "w") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(HERE, "results", "recall_strata_sizes.json"), "w") as f:
        json.dump(sizes, f, indent=1)
    print(json.dumps(sizes))


if __name__ == "__main__":
    main()
