# *============================================================================*
# Requires: dplyr, readr
cat("*========== VADER (country lexicons) ==========*\n")
library(dplyr)
library(readr)

# *--------------------------------- Results ----------------------------------*
# Alternate VADER run used only for Appendix Table 18 (K.1 "Comparing VADER
# implementations"): tweets scored directly with each country's own VADER
# lexicon, rather than the translation-first baseline
# (sentiment_results_VADER.R). Only available for the four languages a
# country-specific lexicon was found for.
# Read in data:
input_name <- "complete_dataset"
model_name <- "VADER"
raw_results_class <- "lexicon"
results_class <- "lexicon_country"

countries <- c("DE", "FR", "IT", "PT")

vader_country_scores_df <- data.frame()
vader_country_counts_df <- data.frame()

filename <- paste0(input_name, "_", model_name, "_country_lexicon.csv")

results_df <- read_csv(file.path("results", raw_results_class, filename),
  col_types = list("tweet_id" = "c")
)

results_df$argmax_sentiment <- sapply(
  results_df$argmax_sentiment,
  function(x) c("negative", "neutral", "positive")[x + 1]
)

for (cntry in countries) {
  confusion_input <- results_df |>
    filter(country == cntry)

  res <- evaluate_confusion(confusion_input, vader_country_counts_df,
    vader_country_scores_df,
    fold = "none", model_name = model_name,
    prompt = "none", country = cntry
  )
  vader_country_counts_df <- res$counts_df
  vader_country_scores_df <- res$scores_df
}

save_result(vader_country_counts_df, "counts", results_class)
save_result(vader_country_scores_df, "scores", results_class)
# *============================================================================*
