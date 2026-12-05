#!/usr/bin/env bash
# Off-the-shelf XLM-T sentiment over the full dataset
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

python -m src.encoders.full_model_run \
  -m cardiffnlp/twitter-xlm-roberta-base-sentiment \
  -op complete_dataset_twitter_xlm_roberta_base_sentiment_ \
  -bs 16 -ng 1
