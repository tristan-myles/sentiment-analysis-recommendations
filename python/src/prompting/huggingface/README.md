# Open-source LLMs (Llama 3, Llama 3.1, and Mistral v0.3)

Runs the open LLMs on every tweet: Llama 3 8B, Llama 3.1 8B, and Mistral
v0.3 7B off-the-shelf, plus Llama 3 8B and Mistral v0.3 7B fine-tuned with
Low-Rank Adaptation (LoRA). It uses the same prompts and helpers as
`../chatgpt/`.

| Action | Models | `.env` |
|---|---|---|
| `full_model_run` (off-the-shelf) | `meta-llama/Meta-Llama-3-8B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3` | `full_model_run/.env`: `HF_AUTH_TOKEN` |
| `train_lora_tune` | `meta-llama/Meta-Llama-3-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3` | `train_lora_tune/.env`: `WANDB_API_KEY` |
| `full_model_run` (fine-tuned) | same two, plus a LoRA adapter per fold | `full_model_run/.env`: `HF_AUTH_TOKEN` |

## full_model_run (off-the-shelf)

- **What it does:** prompts a base Llama/Mistral model over every prompt
  type and writes sentiment predictions.
- **Inputs:** `python/src/data/outputs/complete_cv_dataset.xlsx`
- **Outputs:** one `.xlsx` per country to the shared `prompting/outputs/`
- **Run:**
  ```
  full_model_run/bash_scripts/run_llama-3.1-8b.sh
  full_model_run/bash_scripts/run_llama-3-8b.sh
  full_model_run/bash_scripts/run_mistral-7b.sh
  ```
- **Needs:** `HF_AUTH_TOKEN` in `full_model_run/.env`

## train_lora_tune (LoRA fine-tuning)

- **What it does:** LoRA fine-tunes Llama 3 / Mistral v0.3 per
  cross-validation (CV) fold via Optuna-driven Ray Tune hyperparameter (HP)
  search (7 hyperparameters, including the `temperature` used later at
  inference).
- **Inputs:** `python/src/data/outputs/{train,val}/*.xlsx`
- **Outputs:** per-fold LoRA adapter checkpoints, plus
  `<model>_all_fold.csv` / `<model>_best_fold.csv`
- **Run:**
  ```
  train_lora_tune/bash_scripts/run_llama-3-8b.sh
  train_lora_tune/bash_scripts/run_mistral-7b.sh
  ```
- **Needs:** a graphics processing unit (GPU), and `WANDB_API_KEY` in `train_lora_tune/.env`.
  If you don't have a wandb account or don't want to log to it, remove the
  `os.environ["WANDB_API_KEY"] = ...` line from `train_lora_tune/__main__.py`
  and change `report_to="wandb"` to `report_to="none"`. This script
  doesn't read `HF_AUTH_TOKEN`; for gated Llama, run `huggingface-cli login`
  first (or run `full_model_run` once, which caches the token).

## full_model_run (fine-tuned inference)

- **What it does:** loads a base model, merges in a fold's LoRA adapter,
  picks that fold's best temperature from `train_lora_tune`'s HP-search
  results, and runs inference.
- **Inputs:** a single val fold (e.g. `data/outputs/val/val_fold_0.xlsx`),
  an adapter path (`-ap`), and `best_results.csv` (`-br`)
- **Outputs:** one `.xlsx` per country/fold to `prompting/outputs/`
- **Run:**
  ```
  full_model_run/bash_scripts/run_llama-3-8b_fine_tuned.sh
  full_model_run/bash_scripts/run_mistral-7b_fine_tuned.sh
  ```
- **Needs:** `HF_AUTH_TOKEN` in `full_model_run/.env`, and the fine-tuned
  LoRA adapters in `model_weights/`

**The fine-tuned adapter weights aren't included in this repo** because of
their size, but they're available on request (see the contact
details in the [main README](../../../../README.md#contact)).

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
`R/src/process_sentiment_results/results/prompting/{multiple_tweets_prompt,annotation_long,fine_tuned}/`.
These are the published runs (one LoRA run per model, `zero_shot` prompt,
country-specific language instructions, 5 trials/fold).
