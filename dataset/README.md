# Annotated multilingual COVID-19 tweets

2,530 tweets about COVID-19 from eight European countries, each hand-labelled for sentiment.

## Contents

| Country | Language | Tweets | Search terms |
|---|---|---|---|
| DE | German | 300 | 31 |
| ES | Spanish | 300 | 28 |
| FR | French | 300 | 36 |
| IT | Italian | 300 | 38 |
| NL | Dutch | 300 | 29 |
| PL | Polish | 300 | 21 |
| PT | Portuguese | 300 | 23 |
| UK | English | 430 | 34 |

Tweets date from January 2020 to January 2022. They were collected with
country-specific COVID-19 search terms (`search_term`) and sampled per
country.

## Columns

| Column | Meaning |
|---|---|
| `tweet_id` | Twitter tweet ID (keep as text) |
| `created_at` | Date posted, `YYYY-MM-DD` |
| `country` | Country sample the tweet belongs to |
| `search_term` | Search term that retrieved the tweet |
| `text` | Tweet ID in place of the tweet text (see [Licence and terms](#licence-and-terms)) |
| `sentiment` | -1 negative, 0 neutral, 1 positive |

## Annotation

- DE, ES, FR, IT, NL, PL, PT: one annotator per language. For DE and FR a second annotator labelled the same 300 tweets to measure agreement; the first annotator's labels are the ones in this file.
- UK: three annotators labelled each tweet, and the label is the majority vote. 

Sentiment agreement:

| Sample | Measure | Overall | Negative | Neutral | Positive |
|---|---|---|---|---|---|
| UK (3 annotators) | Fleiss' kappa | 0.57 | 0.70 | 0.38 | 0.60 |
| FR (2 annotators) | Cohen's kappa | 0.64 | 0.71 | 0.58 | 0.62 |
| DE (2 annotators) | Cohen's kappa | 0.50 | 0.59 | 0.42 | 0.47 |

Most disagreements (83-85%) are between neutral and a polar label rather than between negative and positive.

## Licence and terms

In line with the X Terms of Service, we share tweet IDs only, not tweet text. To obtain the full tweets, you will need to rehydrate the IDs using the X API, subject to X’s Terms of Service. Some tweets may no longer be available if they have been deleted or made private since collection.
