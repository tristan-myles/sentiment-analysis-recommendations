# Python data preparation and model actions

The Python component of this work prepares the annotated dataset and runs
the sentiment models for all three model classes: lexicons, encoder
language models, and LLMs. The model outputs are then analysed in R (see
[`R/README.md`](../R/README.md)).

## Setup

Use Python 3.12 and run the commands below from `python/`. The
requirements for every action are in `requirements.txt`:

```bash
pip install -r requirements.txt
# or, with uv:
uv pip install -r requirements.txt
```

`encoders/` and `prompting/huggingface/` need a GPU.

Every action loads `logging_configuration.ini` from the repo root. Some
actions need an access token; see each action's README for details.

## Structure

```
src/
├── data/                 1. annotations -> combined dataset + 5-fold CV split
├── lexicon/              2. VADER
├── encoders/             2. XLM-T / Bernice encoders
├── prompting/            2. LLMs
│   ├── chatgpt/              GPT-4o mini
│   ├── huggingface/          Llama 3 / 3.1, Mistral v0.3
│   └── get_prompt_length/    prompt lengths for RQ3
└── utilities/            shared helpers, not run directly
```

Every model stage follows the same shape:

```
data/  ->  lexicon/ | encoders/ | prompting/  ->  <stage>/outputs/  ->  move_results.sh  ->  R/src/process_sentiment_results/results/<stage>/
```

`<stage>` = `lexicon` | `encoders` | `prompting`

**The results from these scripts are already in this repo:** `R/src/process_sentiment_results/results/`.

- **`data/`**: merges the UK annotators by majority vote, computes
  inter-annotator agreement, builds the 5-fold CV split and the final released
  dataset CSV.
- **`lexicon/`**: VADER, two ways: translate to English and score with
  English VADER, or score in the source language with a per-language VADER
  port (DE/FR/IT/PT).
- **`encoders/`**: Bernice and different versions of Twitter-XLM-RoBERTa. `full_model_run` scores
  with the off-the-shelf sentiment model; `train_hp_tune` fine-tunes with a Ray Tune hyperparameter search.
- **`prompting/`**: LLMs, three prompt types, each with country-specific language or English
  instructions. `chatgpt/` calls the OpenAI API. `huggingface/full_model_run`
  runs Llama / Mistral off-the-shelf, or with a fine-tuned LoRA adapter;
  `huggingface/train_lora_tune` trains those adapters. Prompts and
  helpers sit in `prompting/` itself.
- **`utilities/`**: helpers imported by the actions above (e.g. the `timer`
  that logs run times). `data/utilities/` and `prompting/utilities.py` hold
  each stage's own helpers.

| Folder | Writes to | Moved to `R/src/process_sentiment_results/results/` | README |
|---|---|---|---|
| `data/` | `data/outputs/`, `dataset/` | not moved | [`src/data/README.md`](src/data/README.md) |
| `lexicon/` | `lexicon/outputs/` | `lexicon/` | [`src/lexicon/README.md`](src/lexicon/README.md) |
| `encoders/` | `encoders/{full_model_run,train_hp_tune}/outputs/` | `encoders/{base,fine_tuned}/` | [`src/encoders/README.md`](src/encoders/README.md) |
| `prompting/` | `prompting/outputs/` | `prompting/{multiple_tweets_prompt,fine_tuned,annotation_long}/` | [`src/prompting/README.md`](src/prompting/README.md) |

Each folder's README lists its models, `.env` requirements, and run commands.
