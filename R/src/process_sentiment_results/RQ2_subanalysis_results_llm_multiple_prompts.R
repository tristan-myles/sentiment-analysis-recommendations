# *============================================================================*
# Requires: dplyr, readxl, rjson
cat("*== RQ2 sub-analysis: LLM (multiple prompts) ==*\n")
library(dplyr)
# *--------------------------------- Results ----------------------------------*
# Read in data:
input_name <- "complete_cv_dataset"
model_names <- c(
  "Llama-3.1-8B-Instruct",
  "Meta-Llama-3-8B-Instruct",
  "Mistral-7B-Instruct-v0.3",
  "gpt-4o-mini-2024-07-18"
)
prompt_types <- c("zero_shot", "few_shot_static", "annotation")
n_folds <- 5
results_class <- "multiple_tweets_prompt"
countries <- c("DE", "ES", "FR", "IT", "NL", "PL", "PT", "UK")
english_suffix <- c("", "_english")

# Structure
# Model
# Country
# Fold
# Data (Have data as an item incase we want metrics as an item)
train_fold_ids <- list()
val_fold_ids <- list()
tweet_id_lang_df <- readxl::read_excel("ID_Language.xlsx")

for (i in 0:(n_folds - 1)) {
  fold <- paste("fold", i, sep = "_")

  train_filename <- file.path(
    "cv_data", "train",
    paste("train_fold_", i, ".xlsx", sep = "")
  )
  val_filename <- gsub("train", "val", train_filename)

  train_fold_df <- readxl::read_excel(train_filename)
  val_fold_df <- readxl::read_excel(val_filename)

  # Perhaps better to join once and filter using train and val_fold_ids
  train_fold_df <- train_fold_df |>
    dplyr::left_join(tweet_id_lang_df, by = "tweet_id")
  train_fold_ids[[fold]] <- train_fold_df |>
    select(tweet_id, country)

  val_fold_df <- val_fold_df |>
    dplyr::left_join(tweet_id_lang_df, by = "tweet_id")
  val_fold_ids[[fold]] <- val_fold_df |>
    select(tweet_id, country)
}
val_fold_ids[[fold]]


data_list <- list()
tweet_json <- rjson::fromJSON(file = "tweets_per_fold.json")
counts_df <- data.frame()
scores_df <- data.frame()

sa_counts_df <- data.frame()
sa_scores_df <- data.frame()
sa_results_list <- list()

n_repeat_run_prompts <- length(prompt_types) * length(english_suffix)

for (cntry in countries) {
  cat(sprintf(
    "%s - %d models * %d repeat runs across %d prompts\n",
    cntry, length(model_names), n_folds, n_repeat_run_prompts
  ))
  for (prompt_base in prompt_types) {
    for (suffix in english_suffix) {
      prompt <- paste0(prompt_base, suffix)
      for (model_name in model_names) {
        for (r in 0:4) {
          run <- paste0("RN-", r)
          index_name <- c(model_name, prompt, run, cntry)
          temp_index <- index_name

          fold <- paste("fold", r, sep = "_")
          index_name <- c(model_name, prompt, run, cntry, fold)

          data_list[[model_name]][[prompt]][[run]][[cntry]][[fold]] <- list()
          filtered_tweet_json <- tweet_json[[cntry]][[fold]]

          data_list[[index_name]][["ids"]] <- sapply(
            0:2, function(j) filtered_tweet_json[[paste("id", j, sep = "_")]]
          )

          data_list[[index_name]][["train_ids"]] <- train_fold_ids[[fold]] |>
            filter(country == cntry) |>
            pull(tweet_id)

          data_list[[index_name]][["val_ids"]] <- val_fold_ids[[fold]] |>
            filter(country == cntry) |>
            pull(tweet_id)

          filename <- paste(
            paste(input_name, paste(temp_index, collapse = "_"),
              sep = "_"
            ),
            ".xlsx",
            sep = ""
          )

          results_df <- readxl::read_excel(file.path(
            "results",
            "prompting",
            results_class,
            prompt,
            filename
          ))

          results_df$argmax_sentiment <- sapply(
            results_df$argmax_sentiment,
            classify_sentiment
          )

          data_list[[index_name]][["data"]] <- results_df

          sa_input_df <- results_df |>
            select(tweet_id, Sentiment, argmax_sentiment)

          # NOTE: NOT FILTERED
          # Sub-analysis results Repeated below for val results
          sa_input_df <- sa_input_df[!(sa_input_df$tweet_id %in% data_list[[index_name]][["ids"]]), ]

          sa_results_list[[model_name]][[prompt]][[run]][[cntry]][[fold]] <- list()

          sa_res <- evaluate_confusion(sa_input_df, sa_counts_df, sa_scores_df,
            fold = fold, model_name = model_name,
            prompt = prompt, country = cntry, run = run
          )
          sa_counts_df <- sa_res$counts_df
          sa_scores_df <- sa_res$scores_df
          sa_results_list[[index_name]][["confusion_df"]] <- sa_res$confusion_df
          sa_results_list[[index_name]][["confusion_mat_plot"]] <- sa_res$confusion_mat_plot

          # Filter so that the folds only relate to the val sets
          confusion_input <- results_df[results_df$tweet_id %in%
            data_list[[index_name]][["val_ids"]], ]

          res <- evaluate_confusion(confusion_input, counts_df, scores_df,
            fold = fold, model_name = model_name,
            prompt = prompt, country = cntry, run = run
          )
          counts_df <- res$counts_df
          scores_df <- res$scores_df
          data_list[[index_name]][["confusion_df"]] <- res$confusion_df
          data_list[[index_name]][["confusion_mat_plot"]] <- res$confusion_mat_plot
        }
      }
    }
  }
}
save_result(sa_counts_df, "repeat_run_counts_rq2", results_class)
save_result(sa_scores_df, "repeat_run_scores_rq2", results_class)

save_result(counts_df, "counts_rq2", results_class)
save_result(scores_df, "scores_rq2", results_class)
# *============================================================================*
