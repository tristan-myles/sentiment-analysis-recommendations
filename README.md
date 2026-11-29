# Social Media Analysis in the Transformers Era

> Naidoo, T., Ferguson, N., Camacho-Collados, J. *Social Media Analysis in
> the Transformers Era: Insights and Recommendations from a COVID-19 Case
> Study on Multilingual Sentiment Analysis.* Accepted for publication at
> ICWSM 2026.

Using a manually annotated, multilingual dataset of 2,530 COVID-19-related
tweets across 8 languages, we empirically compared sentiment classification
approaches across three model classes: lexicons, encoder language models (LMs),
and large language models (LLMs). For the LLM class, we additionally compared different prompting
strategies.

A key goal of this work is to help non-expert, applied researchers choose
an appropriate approach for their own setting, including cases where using
an LLM isn't feasible, e.g. due to cost or data privacy. We consider
non-expert users to span a broad spectrum, from those with some background
in sentiment analysis to those with only basic coding skills and no prior
NLP experience.

The table below summarises our practical experience with each model class
across seven categories: accuracy, runtime, ease of use, versatility, data
required, data privacy, and cost. Each rating combines our quantitative
results with qualitative considerations. You can use the table to identify
the model class best suited to the categories that matter most for your
own use case. See Section 5.3 ("Recommendations for the non-expert user")
in our paper for a description of each category and the full discussion
behind each rating.

## Recommendations

| Model class | Open-source | Fine-tuned | Example | Accuracy | Runtime | Ease of use | Versatility | Data required | Data privacy | Cost |
|---|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Lexicon | Yes | No | VADER | ❌ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| Encoder LM | Yes | No | XLM-T | ⚠️ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| Encoder LM (FT) | Yes | Yes | XLM-T (FT) | ✅ | ✅ | ⚠️ | ⚠️ | ❌ | ✅ | ✅ |
| LLM (open) | Yes | No | Mistral v0.3 | ⚠️ | ⚠️ | ⚠️ | ✅ | ✅ | ✅ | ⚠️ |
| LLM (open, FT) | Yes | Yes | Mistral v0.3 (FT) | ✅ | ⚠️ | ❌ | ⚠️ | ❌ | ✅ | ⚠️ |
| LLM (closed) | No | No | GPT-4o mini | ✅ | ⚠️ | ✅ | ✅ | ✅ | ❌ | ❌ |

✅ Recommended, ⚠️ Caution, ❌ Not recommended. Red-Amber-Green assessment
of model suitability across practical deployment criteria, combining
quantitative performance with qualitative considerations (paper Table 5;
"FT" indicates a fine-tuned model).

## Code

This project uses both Python and R, for different stages of the pipeline:

- **`python/`** runs the sentiment models across three model classes:
  lexicon, encoder LMs, and LLMs.
- **`R/`** analyses the resulting predictions. It's an `orderly` project
  that turns them into the paper's tables, figures, and reported numbers.

```
python/   raw data -> processed data -> run models (lexicon / encoder / LLM) -> results
                                                                                    │
                                                                                    ▼
R/        results -> processed results -> task per RQ -> paper's tables, figures,
          and reported numbers
```

- [`python/README.md`](python/README.md): setup and how to run each model
- [`R/README.md`](R/README.md): setup and how the analysis pipeline fits together
- [`dataset/README.md`](dataset/README.md): the released, annotated tweet dataset

## Contact

For any questions about the paper or reproducing these results, please contact t.naidoo21@imperial.ac.uk
