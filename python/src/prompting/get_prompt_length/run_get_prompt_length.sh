#!/usr/bin/env bash
# Prompt character length per country/prompt/fold, for RQ3
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

# output is appended to, so start fresh
rm -f prompt_length.csv

for prompt in zero_shot few_shot few_shot_static annotation annotation_few_shot; do
  for ev in "" -ev; do
    python -m src.prompting.get_prompt_length -p "$prompt" $ev
  done
done
