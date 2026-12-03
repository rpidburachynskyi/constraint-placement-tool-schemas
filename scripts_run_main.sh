#!/bin/zsh
# Main run as pre-registered in prereg.md. Usage: zsh scripts_run_main.sh
cd "$(dirname "$0")"
: "${OPENROUTER_API_KEY:?export OPENROUTER_API_KEY before running}"
R='{"effort":"low"}'
run() { .venv/bin/python -m src.run --items "$3" --reps 3 --max-tokens 4096 --workers 32 --reasoning $R --budget 8 --run "$1" --model "$2" "${@:4}" 2>&1 | sed "s|^|$1 |"; }
run main_qwen3-14b "qwen/qwen3-14b:DeepInfra" results/main_items.json &
run main_gpt-5-nano "openai/gpt-5-nano:OpenAI" results/main_items.json &
run main_gpt-5-mini "openai/gpt-5-mini:OpenAI" results/main_items.json &
run main_claude-haiku-5.5 "anthropic/claude-haiku-5.5:Anthropic" results/main_items.json &
run main_gemini-2.5-flash-lite "google/gemini-2.5-flash-lite:Google AI Studio" results/main_items.json &
run main_mistral-small-3.2 "mistralai/mistral-small-3.2-24b-instruct:Mistral" results/main_items.json &
run main_gpt-oss-20b "openai/gpt-oss-20b:Groq" results/main_items.json &
run main_gemma-3-27b "google/gemma-3-27b-it:DeepInfra" results/main_items.json &
wait
for m in gpt-5-nano gpt-5-mini; do
  run strict_$m "openai/$m:OpenAI" results/main_items_core.json --mode strict --conds KW,NONE &
  run strictTplain_$m "openai/$m:OpenAI" results/main_items_core.json --mode strictT-plain --conds KW,NONE &
done
# stage 6: downstream effect of repair on prose-sourced items (NATURAL comes from the main runs)
for spec in "qwen3-14b|qwen/qwen3-14b:DeepInfra" "gpt-5-nano|openai/gpt-5-nano:OpenAI" "claude-haiku-5.5|anthropic/claude-haiku-5.5:Anthropic" "mistral-small-3.2|mistralai/mistral-small-3.2-24b-instruct:Mistral"; do
  run repair_${spec%%|*} "${spec#*|}" results/repair_items.json --conds REPAIRED,LLMFIX &
done
run strictnat_gpt-5-nano "openai/gpt-5-nano:OpenAI" results/repair_items.json --mode strict --conds NATURAL,REPAIRED &
wait
echo ALL DONE
