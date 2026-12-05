#!/usr/bin/env bash
# Fine-tune cardiffnlp/twitter-xlm-roberta-base-sentiment (5-fold CV hyperparameter search)
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

python -m src.encoders.train_hp_tune \
  -m cardiffnlp/twitter-xlm-roberta-base-sentiment \
  -op xlm-roberta-base-hp \
  -nt 15 -s \
  -t /tmp/encoders_ray
