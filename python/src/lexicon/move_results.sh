#!/usr/bin/env bash
# Move lexicon outputs into R process_sentiment_results
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"
R_RESULTS=../R/src/process_sentiment_results/results

mv src/lexicon/outputs/complete_dataset_VADER_*.csv "$R_RESULTS/lexicon/"
