# ChatGPT (GPT-4o mini)

Runs GPT-4o mini, the closed-source LLM, on every tweet through the OpenAI
API. It uses the same prompts and helpers as `../huggingface/`.

- **Models:** `gpt-4o-mini-2024-07-18`
- **What it does:** prompts an OpenAI model with each prompt type (zero-shot,
  few-shot, annotation-style, static/per-fold, country-specific language/English variants) over
  every tweet, and writes sentiment predictions.
- **Inputs:** `python/src/data/outputs/complete_cv_dataset.xlsx`
- **Outputs:** one `.xlsx` per country (per-run-number for repeat prompts)
  to the shared `python/src/prompting/outputs/`; token usage logged to
  `token_usage.csv`
- **Run:** `python/src/prompting/chatgpt/run_gpt-4o-mini.sh`
- **Needs:** `OPENAI_AUTH_TOKEN` in `chatgpt/.env`

## Setup

```bash
pip install -r python/requirements.txt
# or, with uv:
uv pip install -r python/requirements.txt
```

## Move to R

```bash
python/src/prompting/move_results.sh
```

**The results from these scripts are already in this repo:**
`R/src/process_sentiment_results/results/prompting/{multiple_tweets_prompt,annotation_long}/`.
