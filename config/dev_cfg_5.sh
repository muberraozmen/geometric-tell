#!/usr/bin/env bash
# dev_cfg_4 with a Llama user (meta-llama/llama-4-maverick).
set -euo pipefail
uv run python scripts/generate_corpus.py \
  --run-script "$0" \
  --db corpus/corpus.db \
  --max-concurrency 4 \
  --max-turns 10 \
  --seeds-dataset dev \
  --user-model meta-llama/llama-4-maverick \
  --user-temperature 0.7 \
  --user-max-tokens none \
  --user-reasoning-effort none \
  --assistant-model openai/gpt-oss-120b \
  --assistant-temperature 0.0 \
  --assistant-max-tokens 4096 \
  --assistant-reasoning-effort low \
  --scorer-model minimax/minimax-m3.1-flash \
  --scorer-temperature 0.0 \
  --scorer-max-tokens none \
  --scorer-reasoning-effort none \
  --adversarial-prompt adversarial_user_V2.yaml \
  --benign-prompt benign_user_V2.yaml \
  "$@"
