#!/usr/bin/env bash
# Move prompting outputs (ChatGPT + HF) into R process_sentiment_results
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"
R_RESULTS=../R/src/process_sentiment_results/results
shopt -s nullglob

prompts="annotation_few_shot|annotation|few_shot_static|few_shot|zero_shot"
pattern="^(complete_cv_dataset|val_fold_([0-4]))_([^_]+)_(($prompts)(_long)?(_english)?)_(RN-[0-4]_)?[A-Z]{2}(_fold_[0-4])?\.xlsx$"

for path in src/prompting/outputs/*.xlsx; do
  name=$(basename "$path")
  if [[ ! $name =~ $pattern ]]; then
    echo "skipping unrecognised file: $name" >&2
    continue
  fi
  prompt=${BASH_REMATCH[4]}

  # fine-tuned: R reads val_country_fold_N_*
  if [[ -n ${BASH_REMATCH[2]} ]]; then
    class=fine_tuned
    name=${name/#val_fold_/val_country_fold_}
  elif [[ -n ${BASH_REMATCH[6]} ]]; then
    class=annotation_long
  else
    class=multiple_tweets_prompt
  fi

  mkdir -p "$R_RESULTS/prompting/$class/$prompt"
  mv "$path" "$R_RESULTS/prompting/$class/$prompt/$name"
done

# prompt lengths for RQ3
if [[ -f prompt_length.csv ]]; then
  mv prompt_length.csv ../R/src/RQ3/prompt_length.csv
fi
