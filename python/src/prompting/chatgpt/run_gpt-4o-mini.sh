#!/usr/bin/env bash
# GPT-4o mini: every prompt, native + English instructions
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

MODEL=gpt-4o-mini-2024-07-18
INPUT=src/data/outputs/complete_cv_dataset.xlsx

for ev in "" -ev; do
  # static prompts, 5 repeat runs
  for prompt in zero_shot few_shot_static annotation annotation_long; do
    for rn in {0..4}; do
      python -m src.prompting.chatgpt \
        -i "$INPUT" -m "$MODEL" -p "$prompt" -rn "$rn" $ev
    done
  done
  # per-fold example prompts, all 5 folds per call
  for prompt in few_shot annotation_few_shot annotation_few_shot_long; do
    python -m src.prompting.chatgpt \
      -i "$INPUT" -m "$MODEL" -p "$prompt" $ev
  done
done
