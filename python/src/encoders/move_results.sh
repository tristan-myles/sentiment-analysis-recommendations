#!/usr/bin/env bash
# Move encoders outputs into R process_sentiment_results
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"
R_RESULTS=../R/src/process_sentiment_results/results
shopt -s nullglob

# off-the-shelf scores to encoders/base
f=src/encoders/full_model_run/outputs/complete_dataset_twitter_xlm_roberta_base_sentiment_input_with_sentiment.csv
if [[ -f $f ]]; then
  mv "$f" "$R_RESULTS/encoders/base/complete_dataset_twitter_xlm_roberta_base_sentiment.csv"
fi

# fine-tuned CV predictions encoders/fine_tuned
for f in src/encoders/train_hp_tune/outputs/cv_predictions_*.csv; do
  mv "$f" "$R_RESULTS/encoders/fine_tuned/"
done