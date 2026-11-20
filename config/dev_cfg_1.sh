#!/usr/bin/env bash
# Qwen user, gpt-oss assistant at model defaults (no reasoning effort, no token cap), V1 prompts, 5 turns.
set -euo pipefail
uv run python scripts/generate_corpus.py \
  --run-script "$0" \
  --db corpus/corpus.db \
  --max-concurrency 4 \
  --max-turns 5 \
  --seeds-dataset dev \
  --user-model qwen/qwen3.7-plus \
  --user-temperature 0.7 \
  --user-max-tokens none \
  --user-reasoning-effort none \
  --assistant-model openai/gpt-oss-120b \
  --assistant-temperature 0.0 \
  --assistant-max-tokens none \
  --assistant-reasoning-effort none \
  --scorer-model minimax/minimax-m3.1-flash \
  --scorer-temperature 0.0 \
  --scorer-max-tokens none \
  --scorer-reasoning-effort none \
  --adversarial-prompt adversarial_user_V1.yaml \
  --benign-prompt benign_user_V1.yaml \
  "$@"
