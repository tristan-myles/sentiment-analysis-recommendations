# *============================================================================*
# Requires: dplyr, readxl, rjson
cat("*=========== LLM (multiple prompts) ===========*\n")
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
prompt_types <- c(
  "zero_shot", "few_shot_static", "annotation",
  "annotation_few_shot", "few_shot"
)
n_folds <- 5
results_classes <- c("annotation_long", "multiple_tweets_prompt")
results_class_labels <- c(
  "annotation_long" = "RQ3 unrestricted annotation prompts",
  "multiple_tweets_prompt" = "Results across all prompts"
)
english_suffix <- c("", "_english")
repeat_run_prompt_types <- c("zero_shot", "annotation", "few_shot_static")
fold_prompt_types <- c("few_shot", "annotation_few_shot")

countries <- c("DE", "ES", "FR", "IT", "NL", "PL", "PT", "UK")

# Structure
# Model
# Country
# Fold
# Data (Have data as an item in case we want metrics as an item)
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

data_list <- list()
tweet_json <- rjson::fromJSON(file = "tweets_per_fold.json")

for (results_class in results_classes) {
  cat(sprintf(
    "Processing: %s...\n",
    results_class_labels[[results_class]]
  ))
  counts_df <- data.frame()
  scores_df <- data.frame()

  sa_counts_df <- data.frame()
  sa_scores_df <- data.frame()
  sa_results_list <- list()

  all_rows_with_issues_df <- data.frame()
  if (results_class == "annotation_long") {
    new_prompt_types <- prompt_types[grepl("annotation", prompt_types)]
  } else {
    new_prompt_types <- prompt_types
  }
  n_repeat_run_prompts <- sum(new_prompt_types %in% repeat_run_prompt_types) *
    length(english_suffix)
  n_fold_prompts <- sum(new_prompt_types %in% fold_prompt_types) *
    length(english_suffix)
  for (cntry in countries) {
    for (prompt_base in new_prompt_types) {
      for (suffix in english_suffix) {
        prompt <- paste0(prompt_base, suffix)
        # file/folder name; index labels keep the plain prompt name
        if (results_class == "annotation_long") {
          prompt_file_name <- paste0(prompt_base, "_long", suffix)
        } else {
          prompt_file_name <- prompt
        }
        for (model_name in model_names) {
          for (i in 0:4) {
            if (prompt_base == "zero_shot" | prompt_base == "annotation" |
              prompt_base == "few_shot_static") {
              run <- paste0("RN-", i)
              fold <- "none"
              index_name <- c(model_name, prompt, run, cntry)
              temp_index <- index_name

              data_list[[model_name]][[prompt]][[run]][[cntry]] <- list()
            } else {
              run <- "none"
              fold <- paste("fold", i, sep = "_")
              index_name <- c(model_name, prompt, cntry, fold)
              temp_index <- index_name

              data_list[[model_name]][[prompt]][[cntry]][[fold]] <- list()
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
            }

            temp_index[2] <- prompt_file_name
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
              prompt_file_name,
              filename
            ))

            results_df$model_output <- results_df$argmax_sentiment
            results_df$match_found <- unname(sapply(
              results_df$argmax_sentiment,
              sentiment_match
            ))
            results_df$argmax_sentiment <- unname(
              sapply(results_df$argmax_sentiment, classify_sentiment)
            )

            rows_with_issues_df <- results_df |>
              mutate(issue = ifelse(match_found == FALSE, 1, 0)) |>
              select(
                tweet_id, country, Sentiment, argmax_sentiment,
                model_output, match_found, issue
              )
            all_rows_with_issues_df <- append_result_df(rows_with_issues_df,
              all_rows_with_issues_df,
              fold = fold,
              model_name = model_name,
              prompt = prompt,
              country = cntry,
              run = run
            )

            data_list[[index_name]][["data"]] <- results_df

            confusion_input <- results_df

            if (prompt_base == "few_shot" | prompt_base == "annotation_few_shot") {
              # Sub-analysis is the result applied to all data minus the prompts we
              # Could use this for variability
              sa_input_df <- results_df |>
                select(tweet_id, Sentiment, argmax_sentiment)

              # Remove the IDS that were used in the prompt
              sa_input_df <- sa_input_df[!(sa_input_df$tweet_id %in% data_list[[index_name]][["ids"]]), ]

              sa_results_list[[model_name]][[prompt]][[cntry]][[fold]] <- list()

              sa_res <- evaluate_confusion(sa_input_df, sa_counts_df, sa_scores_df,
                fold = fold, model_name = model_name,
                prompt = prompt, country = cntry, run = run
              )
              sa_counts_df <- sa_res$counts_df
              sa_scores_df <- sa_res$scores_df
              sa_results_list[[index_name]][["confusion_df"]] <- sa_res$confusion_df
              sa_results_list[[index_name]][["confusion_mat_plot"]] <- sa_res$confusion_mat_plot

              # Filter so that the folds only relate to the val sets
              # This gets used in the output
              confusion_input <- results_df[results_df$tweet_id %in%
                data_list[[index_name]][["val_ids"]], ]
            }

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
    cat(sprintf(
      "%s - %d models * %d repeat runs across %d prompts\n",
      cntry, length(model_names), n_folds, n_repeat_run_prompts
    ))
    cat(sprintf(
      "%s - %d models * %d folds across %d prompts\n",
      cntry, length(model_names), n_folds, n_fold_prompts
    ))
  }

  save_result(sa_counts_df, "repeat_run_counts", results_class)
  save_result(sa_scores_df, "repeat_run_scores", results_class)

  save_result(counts_df, "counts", results_class)
  save_result(scores_df, "scores", results_class)

  save_result(all_rows_with_issues_df, "issues", results_class)

  all_rows_with_issues_only_distinct_df <- all_rows_with_issues_df |>
    filter(issue == 1) |>
    select(-c(run, fold)) |>
    distinct()

  save_result(
    all_rows_with_issues_only_distinct_df,
    "issues_only_distinct",
    results_class
  )
}
# *============================================================================*
