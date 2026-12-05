#!/usr/bin/env bash
# Fine-tune jhu-clsp/bernice (5-fold CV hyperparameter search)
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

python -m src.encoders.train_hp_tune \
  -m jhu-clsp/bernice \
  -op bernice \
  -nt 15 -s \
  -t /tmp/encoders_ray
