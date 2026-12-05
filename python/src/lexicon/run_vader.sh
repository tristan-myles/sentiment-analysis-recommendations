#!/usr/bin/env bash
# VADER: country lexicons, then translate-to-English
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

for mode in source translate; do
  python -m src.lexicon -m "$mode"
done
