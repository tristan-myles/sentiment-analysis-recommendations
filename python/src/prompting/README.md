# LLM prompting

Prompts each LLM with every prompt type over every tweet and writes
sentiment predictions. `chatgpt/` and `huggingface/` share one prompt set,
one set of helpers, and one output folder. The following LLMs were used:

- GPT-4o mini: [`gpt-4o-mini-2024-07-18`](https://platform.openai.com/docs/models/gpt-4o-mini)
- Llama 3 8B: [`meta-llama/Meta-Llama-3-8B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
- Llama 3.1 8B: [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- Mistral v0.3 7B: [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)

| Folder | Models | `.env` | README |
|---|---|---|---|
| `chatgpt/` | GPT-4o mini, via the OpenAI API | `chatgpt/.env`: `OPENAI_AUTH_TOKEN` | [`chatgpt/README.md`](chatgpt/README.md) |
| `huggingface/full_model_run/` | off-the-shelf Llama 3 8B, Llama 3.1 8B, Mistral v0.3 7B; fine-tuned inference for Llama 3 8B and Mistral v0.3 7B | `full_model_run/.env`: `HF_AUTH_TOKEN` | [`huggingface/README.md`](huggingface/README.md) |
| `huggingface/train_lora_tune/` | LoRA fine-tuning of Llama 3 8B and Mistral v0.3 7B | `train_lora_tune/.env`: `WANDB_API_KEY` | [`huggingface/README.md`](huggingface/README.md) |
| `get_prompt_length/` | none | none | below |

## Prompt types

`zero_shot`, `few_shot`, `few_shot_static`, `annotation`,
`annotation_few_shot`, plus `_long` annotation variants. Each runs with
country-specific language instructions or, with `-ev`, English instructions.
`few_shot` / `annotation_few_shot` take their examples from the CV fold.

## Shared files

- `prompts.yml`: every prompt, per country and prompt type
- `tweets_per_fold.json`: example tweets for the per-fold prompts
- `utilities.py`: prompt loading, preprocessing, output naming, and the
  prompting loop both folders use
- `outputs/`: where both folders write predictions, one `.xlsx` per
  model / prompt / country (and run number or fold)

## get_prompt_length

- **What it does:** counts each prompt's characters per country / prompt /
  fold, for RQ3. No model calls.
- **Outputs:** `python/prompt_length.csv`
- **Run:** `python/src/prompting/get_prompt_length/run_get_prompt_length.sh`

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

Sorts `outputs/*.xlsx` into `R/src/process_sentiment_results/results/prompting/`:
off-the-shelf runs go into `multiple_tweets_prompt/`, fine-tuned runs into
`fine_tuned/` (renamed `val_country_fold_*`), and `_long` prompts into
`annotation_long/`. Each folder has a subfolder for every prompt it holds,
e.g. `multiple_tweets_prompt/zero_shot/` or
`annotation_long/annotation_long_english/`. It also moves
`prompt_length.csv` to `R/src/RQ3/`.

**The results from these scripts are already in this repo:** `R/src/process_sentiment_results/results/prompting/` and `R/src/RQ3/prompt_length.csv`.
