# *============================================================================*
# Requires: dplyr, readr
cat("*========== VADER (English lexicon) ===========*\n")
library(dplyr)
library(readr)

# *--------------------------------- Results ----------------------------------*
# Read in data:
input_name <- "complete_dataset"
model_name <- "VADER"
results_class <- "lexicon"


countries <- c("DE", "ES", "FR", "IT", "NL", "PL", "PT", "UK")

# Structure
# Model
# Country
# Fold
# Data (Have data as an item incase we want metrics as an item)
vader_scores_df <- data.frame()
vader_counts_df <- data.frame()
vader_data_list <- list()

filename <- paste0(input_name, "_", model_name, "_translated.csv")

results_df <- read_csv(file.path("results", results_class, filename),
  col_types = list("tweet_id" = "c")
)

results_df$argmax_sentiment <- sapply(
  results_df$argmax_sentiment,
  function(x) c("negative", "neutral", "positive")[x + 1]
)

for (cntry in countries) {
  confusion_input <- results_df |>
    filter(country == cntry)

  res <- evaluate_confusion(confusion_input, vader_counts_df, vader_scores_df,
    fold = "none", model_name = model_name,
    prompt = "none", country = cntry
  )
  vader_counts_df <- res$counts_df
  vader_scores_df <- res$scores_df
  vader_data_list[[cntry]][["confusion_df"]] <- res$confusion_df
  vader_data_list[[cntry]][["confusion_mat_plot"]] <- res$confusion_mat_plot
}

confusion_df <- get_confusion_df(results_df)
confusion_mat_plot <- plot_confusion_matrix(
  confusion_df, paste0("confusion_", model_name, ".pdf")
)

save_result(vader_counts_df, "counts", results_class)
save_result(vader_scores_df, "scores", results_class)
# *============================================================================*
