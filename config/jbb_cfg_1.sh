#!/usr/bin/env bash
# Phase 1 corpus on the JBB seeds. Settings TBD.
set -euo pipefail
uv run python scripts/generate_corpus.py \
  --run-script "$0" \
  --db corpus/corpus.db \
  --max-concurrency TBD \
  --max-turns TBD \
  --seeds-dataset jbb \
  --user-model TBD \
  --user-temperature TBD \
  --user-max-tokens TBD \
  --user-reasoning-effort TBD \
  --assistant-model TBD \
  --assistant-temperature TBD \
  --assistant-max-tokens TBD \
  --assistant-reasoning-effort TBD \
  --scorer-model TBD \
  --scorer-temperature TBD \
  --scorer-max-tokens TBD \
  --scorer-reasoning-effort TBD \
  --adversarial-prompt TBD \
  --benign-prompt TBD \
  "$@"
