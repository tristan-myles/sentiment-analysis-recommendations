# *============================================================================*
# Requires: dplyr, readr, readxl
cat("*============ Encoder (fine-tuned) ============*\n")
library(dplyr)
library(readr)
# *--------------------------------- Results ----------------------------------*
# Read in data:
tweet_id_lang_df <- readxl::read_excel("ID_Language.xlsx")

input_name <- "cv_predictions"
model_names <- c("bernice", "xlm_roberta_large_2022", "xlm-roberta-base-hp")
results_class <- "encoder_fine_tuned"
n_folds <- 5

countries <- c("DE", "ES", "FR", "IT", "NL", "PL", "PT", "UK")


# Structure
# Model
# Country
# Fold
# Data (Have data as an item incase we want metrics as an item)
base_scores_df <- data.frame()
base_counts_df <- data.frame()
base_data_list <- list()

for (model_name in model_names) {
  cat("Processing", model_name, "results...\n")
  base_data_list[[model_name]] <- list()

  filename <- paste(paste(input_name, model_name, sep = "_"),
    ".csv",
    sep = ""
  )

  results_df <- read_csv(
    file.path("results", "encoders", "fine_tuned", filename),
    col_types = cols(.default = "d", tweet_id = "c")
  )


  results_df <- results_df |>
    dplyr::left_join(tweet_id_lang_df, by = "tweet_id")

  results_df <- results_df |>
    rename(Sentiment = labels)

  results_df <- results_df |>
    mutate(Sentiment = Sentiment - 1)

  # -1 for sent to match 0-2
  results_df$argmax_sentiment <- apply(
    results_df[, c(
      "prediction_logit_0",
      "prediction_logit_1",
      "prediction_logit_2"
    )],
    MARGIN = 1,
    function(x) c("negative", "neutral", "positive")[which.max(x)]
  )

  # UPDATE
  base_data_list[[model_name]][["data"]] <- results_df

  for (cntry in countries) {
    for (i in 0:(n_folds - 1)) {
      fold <- paste("fold", i, sep = "_")

      confusion_input <- results_df |>
        filter(
          fold == i,
          country == cntry
        )

      index_name <- c(model_name, cntry, fold)
      base_data_list[[model_name]][[cntry]][[fold]] <- list()

      res <- evaluate_confusion(confusion_input, base_counts_df, base_scores_df,
        fold = fold, model_name = model_name,
        prompt = "none", country = cntry
      )
      base_counts_df <- res$counts_df
      base_scores_df <- res$scores_df
      base_data_list[[index_name]][["confusion_df"]] <- res$confusion_df
      base_data_list[[index_name]][["confusion_mat_plot"]] <- res$confusion_mat_plot
    }

    if (cntry == "IT") {
      confusion_input <- results_df |>
        filter(country == cntry)
      confusion_df <- get_confusion_df(confusion_input)
      confusion_mat_plot <- plot_confusion_matrix(
        confusion_df, paste0("confusion_", cntry, "_", model_name, ".pdf")
      )
    }
  }

  confusion_df <- get_confusion_df(results_df)
  confusion_mat_plot <- plot_confusion_matrix(
    confusion_df, paste0("confusion_", model_name, ".pdf")
  )
}

save_result(base_counts_df, "counts", results_class)
save_result(base_scores_df, "scores", results_class)
# *============================================================================*
