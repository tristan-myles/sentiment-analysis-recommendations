# *============================================================================*
# Requires: dplyr, readr
cat("*=============== Encoder (base) ===============*\n")
library(dplyr)
library(readr)

# *--------------------------------- Results ----------------------------------*
input_name <- "complete_dataset"
model_name <- "twitter_xlm_roberta_base_sentiment"
results_class <- "encoder_base"

countries <- c("DE", "ES", "FR", "IT", "NL", "PL", "PT", "UK")


# Structure
# Model
# Country
# Fold
# Data (Have data as an item incase we want metrics as an item)
data_lists <- list()
base_scores_df <- data.frame()
base_counts_df <- data.frame()
base_data_list <- list()

base_data_list[[model_name]] <- list()

filename <- paste(paste(input_name, model_name, sep = "_"),
  ".csv",
  sep = ""
)

results_df <- read_csv(file.path("results", "encoders", "base", filename),
  col_types = list("tweet_id" = "c")
)

results_df |> select(
  tweet_id, country, Sentiment,
  neg_score, neu_score, pos_score
)

# -1 for sent to match 0-2
results_df$argmax_sentiment <- apply(
  results_df[, c(
    "neg_score",
    "neu_score",
    "pos_score"
  )],
  MARGIN = 1,
  function(x) c("negative", "neutral", "positive")[which.max(x)]
)

base_data_list[[model_name]][["data"]] <- results_df

for (cntry in countries) {
  confusion_input <- results_df |>
    filter(country == cntry)

  index_name <- c(model_name, cntry)
  base_data_list[[model_name]][[cntry]] <- list()

  res <- evaluate_confusion(confusion_input, base_counts_df, base_scores_df,
    fold = "none", model_name = model_name,
    prompt = "none", country = cntry
  )
  base_counts_df <- res$counts_df
  base_scores_df <- res$scores_df
  base_data_list[[index_name]][["confusion_df"]] <- res$confusion_df
  base_data_list[[index_name]][["confusion_mat_plot"]] <- res$confusion_mat_plot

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

save_result(base_counts_df, "counts", results_class)
save_result(base_scores_df, "scores", results_class)

data_lists[[results_class]] <- base_data_list
# *============================================================================*
