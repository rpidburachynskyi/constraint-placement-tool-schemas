# Constraint placement in JSON tool schemas

Code, data and raw model outputs for the study
**"Effect of constraint placement in JSON tool schemas on the constraint compliance of arguments in large language model
agent systems"** by Rostyslav Pidburachynskyi and Iryna Dumyn (Lviv Polytechnic National University). The manuscript is
in preparation; this repository will be cited from it.

The study asks whether an LLM passes a tool argument that respects a value constraint (format, range, enum, default,
required) equally well when the constraint is written as a JSON Schema keyword (KW), only in the parameter description
(PROSE), in both places (BOTH), or nowhere (NONE). Items come from BFCL v4; eight models were queried through
OpenRouter with a pinned provider. The design, metrics and analysis were preregistered in [`prereg.md`](prereg.md)
(in Ukrainian) before the main run on 05.11.2026; deviations are listed at the end of that file.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | all code: data loading, item pool, placement operators, model runner, scoring, repairer, analyses, tables, figures |
| `tests/` | unit tests for the constraint extractor and the placement operators |
| `prereg.md` | preregistration and the record of deviations |
| `scripts_run_main.sh` | the exact set of model runs of the main experiment |
| `results/` | item sets, scored responses (`scores_*.jsonl`), every analysis output (`analysis_*.json`, `final_*.json`, …) |
| `cache/runs/*.jsonl.gz` | raw responses of every request (main, strict, repair, pilot, the abandoned DeepInfra run of gpt-oss-20b, and the reissued `finish_reason="error"` requests) |
| `cache/llmfix/` | schema rewrites produced by the LLM baseline (GPT-5 mini) |
| `cache/automatelab/` | MCP tool catalog snapshot used for the placement census (see Data licences) |
| `annotation/` | annotation guidelines, blind annotation packets, LLM annotator outputs, the author's spot checks |
| `figures/` | figures in English (`_en`) and Ukrainian (`_uk`) |

## Setup

Python 3.14.7. `requirements.txt` is the complete environment; it is installed with `--no-deps` because `bfcl-eval`
pulls heavy dependencies that are not needed (only its data files and AST checker are used).

```sh
python -m venv .venv
.venv/bin/pip install --no-deps -r requirements.txt
.venv/bin/python -m pytest -q
```

## Reproducing the analyses (no API calls)

Everything in the manuscript is computed from `results/`:

```sh
.venv/bin/python -m src.analyze main_qwen3-14b main_gpt-5-nano main_gpt-5-mini main_claude-haiku-5.5 \
    main_gemini-2.5-flash-lite main_mistral-small-3.2 main_gpt-oss-20b main_gemma-3-27b
.venv/bin/python -m src.analyze_extra
.venv/bin/python -m src.analyze_more
gunzip -k cache/runs/*.jsonl.gz          # analyze_sens reads the raw responses
.venv/bin/python -m src.analyze_sens
.venv/bin/python -m src.final_ci
.venv/bin/python -m src.tables          # -> draft/tables.json
.venv/bin/python -m src.figures en      # -> figures/fig*_en.png
```

Bootstrap analyses use 10,000 resamples with fixed seeds. Run from a clean environment on 08.11.2026, these commands
reproduced every committed file in `results/` and `figures/` byte for byte.

To re-score from the raw responses (decompressed as above), run `python -m src.score <run> …`.

## Re-running the models

Requires an OpenRouter key in the environment (`OPENROUTER_API_KEY`); the code never reads keys from files.
`zsh scripts_run_main.sh` repeats the main, strict-mode and repair runs; `src/run.py` caches every response and skips
requests already in `cache/runs/`. The original runs cost about 25 USD. Provider behaviour changes over time, so new
responses will not be identical.

## Data licences

- Code: MIT (see `LICENSE`).
- Data produced in this study (item sets, scores, annotations, analyses, model outputs collected here): CC BY 4.0.
- BFCL v4 tasks are not redistributed; they are read from the `bfcl-eval` package (Apache-2.0).
- `cache/automatelab/` is a snapshot of [automatelab/mcp-servers-tool-catalog](https://huggingface.co/datasets/automatelab/mcp-servers-tool-catalog)
  (revision `52ae348`), licensed CC BY 4.0 by automatelab; its own README is kept in that folder.
