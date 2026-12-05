library(orderly)

# Outputs from python model runs
orderly_artefact(
  description = "Processed model output",
  c(
    file.path("outputs", "scores_lexicon.csv"),
    file.path("outputs", "counts_lexicon.csv"),
    file.path("outputs", "scores_lexicon_country.csv"),
    file.path("outputs", "counts_lexicon_country.csv"),
    file.path("outputs", "scores_encoder_base.csv"),
    file.path("outputs", "counts_encoder_base.csv"),
    file.path("outputs", "scores_encoder_fine_tuned.csv"),
    file.path("outputs", "counts_encoder_fine_tuned.csv"),
    file.path("outputs", "scores_multiple_tweets_prompt.csv"),
    file.path("outputs", "counts_multiple_tweets_prompt.csv"),
    file.path("outputs", "repeat_run_counts_multiple_tweets_prompt.csv"),
    file.path("outputs", "repeat_run_scores_multiple_tweets_prompt.csv"),
    file.path("outputs", "issues_multiple_tweets_prompt.csv"),
    file.path("outputs", "issues_only_distinct_multiple_tweets_prompt.csv"),
    file.path("outputs", "scores_rq2_multiple_tweets_prompt.csv"),
    file.path("outputs", "counts_rq2_multiple_tweets_prompt.csv"),
    file.path("outputs", "repeat_run_scores_rq2_multiple_tweets_prompt.csv"),
    file.path("outputs", "repeat_run_counts_rq2_multiple_tweets_prompt.csv"),
    file.path("outputs", "issues_only_distinct_annotation_long.csv"),
    file.path("outputs", "scores_annotation_long.csv"),
    file.path("outputs", "counts_annotation_long.csv"),
    file.path("outputs", "repeat_run_counts_annotation_long.csv"),
    file.path("outputs", "repeat_run_scores_annotation_long.csv"),
    file.path("outputs", "issues_annotation_long.csv"),
    file.path("outputs", "scores_fine_tuned.csv"),
    file.path("outputs", "counts_fine_tuned.csv"),
    file.path("outputs", "repeat_run_counts_fine_tuned.csv"),
    file.path("outputs", "repeat_run_scores_fine_tuned.csv"),
    file.path("outputs", "issues_fine_tuned.csv"),
    file.path("outputs", "issues_only_distinct_fine_tuned.csv")
  )
)

orderly_shared_resource(
  "ID_Language.xlsx",
  "tweets_per_fold.json"
)

orderly_resource("results")

# General sentiment result methods
source("sent_result_methods.R")

# Process results separately due to differences in how they were run
source("sentiment_results_VADER.R")

# Alternate VADER run (country lexicons), used only for Appendix
# Table 18 in RQ1
source("sentiment_results_VADER_country_lexicons.R")

source("sentiment_results_encoder_base.R")

source("sentiment_results_encoder_fine_tuned.R")

source("sentiment_results_llm_multiple_prompts.R")

source("sentiment_results_llm_fine_tuned.R")

# Reruns the static prompts (zero_shot, few_shot_static, annotation) with
# repeated sampling, giving RQ2 the static-side data for its
# static-vs-dynamic F1 variability comparison (Main Text Table 4)
source("RQ2_subanalysis_results_llm_multiple_prompts.R")
