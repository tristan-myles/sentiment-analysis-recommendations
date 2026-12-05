library(dplyr)
library(readr)

scores_lexicon <- "scores_lexicon.csv"
scores_encoder_base <- "scores_encoder_base.csv"
scores_encoder_fine_tuned <- "scores_encoder_fine_tuned.csv"
scores_llm <- "scores_multiple_tweets_prompt.csv"
scores_llm_ft <- "scores_fine_tuned.csv"

counts_lexicon <- "counts_lexicon.csv"
counts_encoder_base <- "counts_encoder_base.csv"
counts_encoder_fine_tuned <- "counts_encoder_fine_tuned.csv"
counts_llm <- "counts_multiple_tweets_prompt.csv"
counts_llm_ft <- "counts_fine_tuned.csv"

names <- c(scores_lexicon, scores_encoder_base, scores_encoder_fine_tuned,
           scores_llm, scores_llm_ft, counts_lexicon, counts_encoder_base,
           counts_encoder_fine_tuned, counts_llm, counts_llm_ft)

paths <- c(file.path("outputs",scores_lexicon),
           file.path("outputs",scores_encoder_base),
           file.path("outputs",scores_encoder_fine_tuned),
           file.path("outputs", scores_llm),
           file.path("outputs", scores_llm_ft),
           file.path("outputs", counts_lexicon),
           file.path("outputs", counts_encoder_base),
           file.path("outputs", counts_encoder_fine_tuned),
           file.path("outputs", counts_llm),
           file.path("outputs", counts_llm_ft))

named_vec <- setNames(paths, names)

orderly_dependency(
  "process_sentiment_results", "latest",
   named_vec
)

scores_multiple_df <- read_csv(scores_llm, show_col_types = FALSE)
scores_encoder_base_df <- read_csv(scores_encoder_base,
                                   show_col_types = FALSE)
scores_encoder_fine_tuned_df <- read_csv(scores_encoder_fine_tuned,
                                         show_col_types = FALSE)
scores_lexicon_df <- read_csv(scores_lexicon,
                              show_col_types = FALSE)
scores_fine_tuned_df <- read_csv(scores_llm_ft,
                                 show_col_types = FALSE)

scores_df <- scores_lexicon_df |>
  rbind(scores_encoder_base_df) |>
  rbind(scores_encoder_fine_tuned_df) |>
  rbind(scores_multiple_df) |>
  rbind(scores_fine_tuned_df)

scores_df <- scores_df |>
  mutate(fold = ifelse(fold=="None", "none", fold),
         prompt = ifelse(prompt=="None", "none", prompt))

scores_df |>
  group_by(model_name, country, prompt) |>
  count() |>
  group_by(prompt) |>
  count()

# -------------------------------
counts_multiple_df <- read_csv(counts_llm, show_col_types = FALSE)
counts_encoder_base_df <- read_csv(counts_encoder_base, show_col_types = FALSE)
counts_encoder_fine_tuned_df <- read_csv(counts_encoder_fine_tuned,
                                         show_col_types = FALSE)
counts_lexicon_df <- read_csv(counts_lexicon, show_col_types = FALSE)
counts_fine_tuned_df <- read_csv(counts_llm_ft, show_col_types = FALSE)

counts_df <- counts_lexicon_df |>
  rbind(counts_encoder_base_df) |>
  rbind(counts_encoder_fine_tuned_df) |>
  rbind(counts_multiple_df) |>
  rbind(counts_fine_tuned_df)

