# Encoder models (XLM-T and Bernice)

Scores every tweet with Twitter encoder models, either off-the-shelf or
fine-tuned per CV fold, and writes sentiment predictions. The following Encoder LMs were used:

- XLM-T<sub>SENT</sub>: [`cardiffnlp/twitter-xlm-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment)
- XLM-T<sub>LARGE</sub>: [`cardiffnlp/twitter-xlm-roberta-large-2022`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-large-2022)
- Bernice: [`jhu-clsp/bernice`](https://huggingface.co/jhu-clsp/bernice)

| Action | Models | `.env` |
|---|---|---|
| `full_model_run` | off-the-shelf XLM-T<sub>SENT</sub> | none |
| `train_hp_tune` | fine-tuning of XLM-T<sub>SENT</sub>, XLM-T<sub>LARGE</sub>, Bernice | `train_hp_tune/.env`: `WANDB_API_KEY` |

`<prefix>` is the `-op` (`--output_prefix`) value set in each run script,
which names that run's output files:

- `full_model_run`: `complete_dataset_twitter_xlm_roberta_base_sentiment_`
- `train_hp_tune`: `xlm-roberta-base-hp`, `xlm_roberta_large_2022`, `bernice`

e.g. `run_bernice.sh` writes `cv_predictions_bernice.csv`.

## full_model_run

- **What it does:** scores every tweet with the off-the-shelf encoder.
- **Inputs:** `python/src/data/outputs/complete_cv_dataset.xlsx`
- **Outputs:** `full_model_run/outputs/<prefix>input_with_sentiment.csv`
  (every input column + `preprocessed_text`, `argmax_sentiment`,
  `neg_score`/`neu_score`/`pos_score`), plus a scores-only CSV
  `<prefix>sentiment_scores_only.csv`
- **Run:** `python/src/encoders/full_model_run/run_xlm_roberta_base.sh`

## train_hp_tune

- **What it does:** 5-fold cross-validation (CV) hyperparameter search (Ray Tune) and evaluation.
- **Inputs:** `python/src/data/outputs/{train,val}/*_fold_{0-4}.xlsx`
- **Outputs:** `train_hp_tune/outputs/cv_predictions_<prefix>.csv`,
  `cv_per_fold_result_<prefix>.json`
- **Run:**
  ```
  train_hp_tune/bash_scripts/run_bernice.sh
  train_hp_tune/bash_scripts/run_xlm_roberta_large_2022.sh
  train_hp_tune/bash_scripts/run_xlm_roberta_base_hp.sh
  ```
- **Needs:** a graphics processing unit (GPU), and `WANDB_API_KEY` in `train_hp_tune/.env`.
  If you don't have a wandb account or don't want to log to it, remove the
  `os.environ["WANDB_API_KEY"] = ...` line from `train_hp_tune/__main__.py`
  and change `report_to="wandb"` to `report_to="none"`.

## Setup

```bash
pip install -r python/requirements.txt
# or, with uv:
uv pip install -r python/requirements.txt
```

## Move to R

```bash
python/src/encoders/move_results.sh
```

**The results from these scripts are already in this repo:** `R/src/process_sentiment_results/results/encoders/{base,fine_tuned}/`.
