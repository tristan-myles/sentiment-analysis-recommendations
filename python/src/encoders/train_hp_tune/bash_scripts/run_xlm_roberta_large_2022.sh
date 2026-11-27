#!/usr/bin/env bash
# Fine-tune cardiffnlp/twitter-xlm-roberta-large-2022 (5-fold CV hyperparameter search)
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

python -m src.encoders.train_hp_tune \
  -m cardiffnlp/twitter-xlm-roberta-large-2022 \
  -op xlm_roberta_large_2022 \
  -nt 15 -s \
  -t /tmp/encoders_ray
