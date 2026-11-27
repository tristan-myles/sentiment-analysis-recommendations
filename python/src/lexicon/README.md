# Lexicon (VADER)

Scores every tweet with VADER, either after machine-translating it to
English or directly in its own language, and writes sentiment
predictions. The following lexicon models were used:

- VADER (English): [`vaderSentiment`](https://github.com/cjhutto/vaderSentiment)
- VADER (French): [`vaderSentiment-fr`](https://github.com/thomas7lieues/vader_FR)
- VADER (German): [`third_party/GerVADER`](https://github.com/KarstenAMF/GerVADER)
- VADER (Italian): [`third_party/VADER-Italian-Sentiment`](https://github.com/AndreaRussoAgid/VADER-Italian-Sentiment)
- VADER (Portuguese): [`third_party/LeIA`](https://github.com/rafjaa/LeIA)

| Mode | Models | `.env` |
|---|---|---|
| `translate` (default) | VADER (English), after `googletrans` translation | none (needs internet access) |
| `source` | VADER (French), VADER (German), VADER (Italian), VADER (Portuguese) | none |

## translate mode (default)

- **What it does:** machine-translates every non-English tweet to English
  (`googletrans`), then scores it with the standard English VADER lexicon.
- **Inputs:** `python/src/data/outputs/complete_cv_dataset.xlsx`
- **Outputs:** `outputs/complete_dataset_VADER_translated.csv`
- **Run:** `python -m src.lexicon -m translate`, or `python/src/lexicon/run_vader.sh` to run both modes

## source mode

- **What it does:** scores tweets directly in their own language with a
  language-specific VADER lexicon, no translation. Only available for the
  4 countries with a lexicon: France, Germany, Italy, Portugal.
- **Inputs:** `python/src/data/outputs/complete_cv_dataset.xlsx`
- **Outputs:** `outputs/complete_dataset_VADER_country_lexicon.csv`
- **Run:** `python -m src.lexicon -m source`, or `python/src/lexicon/run_vader.sh` to run both modes

Both CSVs carry every input column plus `analyzed_text`, `compound_score`,
`argmax_sentiment` (0=negative/1=neutral/2=positive), and
`neg_score`/`neu_score`/`pos_score`. Sentiment is binned from the compound
score: `>= 0.05` positive, `<= -0.05` negative, else neutral.

## Third-party lexicons

GerVADER, VADER-Italian-Sentiment, and LeIA aren't on PyPI, so `third_party/`
holds unmodified copies of them, taken at these commits:

| Folder | Upstream | Commit |
|---|---|---|
| `GerVADER/` | [KarstenAMF/GerVADER](https://github.com/KarstenAMF/GerVADER) | `edb89a2` |
| `VADER-Italian-Sentiment/` | [AndreaRussoAgid/VADER-Italian-Sentiment](https://github.com/AndreaRussoAgid/VADER-Italian-Sentiment) | `f551665` |
| `LeIA/` | [rafjaa/LeIA](https://github.com/rafjaa/LeIA) | `5daede6` |

Each is MIT-licensed. English and French VADER are installed from PyPI via `requirements.txt`.

## Setup

```bash
pip install -r python/requirements.txt
# or, with uv:
uv pip install -r python/requirements.txt
```

## Move to R

```bash
python/src/lexicon/move_results.sh
```

**The results from these scripts are already in this repo:** `R/src/process_sentiment_results/results/lexicon/`.
