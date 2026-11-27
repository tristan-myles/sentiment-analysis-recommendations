# *============================================================================*
# Requires: dplyr, tidyr, readr, stringr
library(dplyr)
library(readr)
library(stringr)
library(tidyr)
options(dplyr.summarise.inform = FALSE)

# Loads ggplot2 and ggtext
orderly_shared_resource("plotting.R")
source("plotting.R")

negative_labels <- c(
  "negativ", "negativo", "negatif", "negatief",
  "negativo", "negatywny", "negativo", "negative"
)
neutral_labels <- c(
  "neutral", "neutro", "neutre", "neutraal",
  "neutro", "neutralny", "neutro", "neutral"
)
positive_labels <- c(
  "positiv", "positivo", "positif", "positief",
  "positivo", "pozytywny", "positivo", "positive"
)
classificaions <- c(negative_labels, neutral_labels, positive_labels)
classificaions_search_text <- paste(classificaions, collapse = "|")

sentiment_match <- function(text) {
  # Extract all matches
  text <- str_replace(tolower(text), "é", "e")
  matches <- str_extract_all(text, paste0("\\b", classificaions_search_text, "\\b"))[[1]]

  if (length(matches) == 0) {
    return(FALSE) # Return NA if no match is found
  } else {
    return(TRUE)
  }
}

classify_sentiment <- function(text) {
  # Extract all matches
  text <- str_replace(tolower(text), "é", "e")

  matches <- str_extract_all(text, paste0("\\b", classificaions_search_text, "\\b"))[[1]]
  if (length(matches) == 0) {
    return("neutral") # Return NA if no match is found
  }

  # Take the first match
  first_match <- matches[1]

  # Assign classification based on the first match
  if (first_match %in% negative_labels) {
    return("negative")
  } else if (first_match %in% neutral_labels) {
    return("neutral")
  } else if (first_match %in% positive_labels) {
    return("positive")
  }
}

get_confusion_df <- function(result_df) {
  confusion_df <- result_df |>
    select(argmax_sentiment, Sentiment) |>
    mutate(Sentiment = Sentiment + 1) |>
    rename(y_true = Sentiment, y_pred = argmax_sentiment) |>
    mutate(
      y_true = ifelse(y_true == 0, "negative", ifelse(y_true == 1, "neutral", "positive")),
      # Prompts be in different languages and french negative is négatif (i.e. é)
      y_pred = str_to_lower(y_pred),
      y_pred = as.factor(y_pred),
      y_true = as.factor(y_true)
    ) |>
    group_by(y_true, y_pred, .drop = FALSE) |>
    summarise(value = n())

  return(confusion_df)
}

plot_confusion_matrix <- function(confusion_df, save_name = "") {
  confusion_mat <- confusion_df |>
    ggplot(aes(x = y_pred, y = y_true, fill = value)) +
    geom_tile() +
    scale_y_discrete(limits = rev) +
    geom_text(aes(label = value),
      colour = ifelse(confusion_df$value > 20, "white", "black")
    ) +
    theme_bw() +
    labs(y = "True label", x = "Predicted label") +
    theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5)) +
    scale_fill_gradient2(
      name = "",
      low = tangerine,
      mid = imperial_light_blue,
      high = imperial_blue,
      midpoint = 6
    ) +
    scale_color_manual(values = c("black", "white")) +
    guides(color = "none") +
    theme(
      text = element_text(family = "Lato thin"),
      legend.position = "right",
      plot.title = element_markdown(size = 14, hjust = 0.5, face = "bold"),
      panel.border = element_blank(),
      axis.line = element_line(color = "black"),
      legend.title = element_text(size = 11, family = "Lato"),
      legend.text = element_text(size = 9, family = "Lato"),
      legend.key.size = unit(0.8, "cm"),
      panel.grid.major = element_line(colour = "white"),
      panel.grid.minor = element_line(colour = "white"),
      axis.text.x = element_text(size = 13, face = "bold"),
      axis.title.x = element_text(size = 15, face = "bold"),
      axis.text.y = element_text(size = 13, face = "bold"),
      axis.title.y = element_text(size = 15, face = "bold")
    )

  if (save_name != "") {
    dir.create(file.path("plots"), showWarnings = FALSE)

    ggsave(file.path("plots", save_name),
      height = 1080, width = 1980, units = "px", dpi = 200,
      confusion_mat, device = cairo_pdf
    )
  }

  return(confusion_mat)
}

# Scores:
# correct classification:
get_count_row <- function(confusion_df) {
  total_n <- confusion_df |>
    ungroup() |>
    summarise(total = sum(value)) |>
    pull()

  correct_n <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    filter(y_true == y_pred) |>
    ungroup() |>
    summarise(total = sum(value)) |>
    pull()

  incorrect_n <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    filter(y_true != y_pred) |>
    ungroup() |>
    summarise(total = sum(value)) |>
    pull()

  incorrect_neg <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    filter(y_pred == "negative" & y_true != "negative") |>
    ungroup() |>
    summarise(total = sum(value)) |>
    pull()

  incorrect_neu <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    filter(y_pred == "neutral" & y_true != "neutral") |>
    ungroup() |>
    summarise(total = sum(value)) |>
    pull()

  incorrect_pos <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    filter(y_pred == "positive" & y_true != "positive") |>
    ungroup() |>
    summarise(total = sum(value)) |>
    pull()

  # Accuracy
  # Negative to positive and vice versa
  neu_jump_df <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    filter((y_pred == "positive" & y_true == "negative") |
      (y_pred == "negative" & y_true == "positive")) |>
    mutate(y_yhat = paste(y_true, y_pred, sep = "_")) |>
    ungroup() |>
    select(y_yhat, value) |>
    pivot_wider(names_from = y_yhat)

  if (!("positive_negative" %in% colnames(neu_jump_df))) {
    neu_jump_df$positive_negative <- 0
  } else if (!("negative_positive" %in% colnames(neu_jump_df))) {
    neu_jump_df$negative_positive <- 0
  }
  # Total n df
  # neu_jump may be missing data if no neg to pos or pos to neg
  count_row <- total_n |> cbind(
    incorrect_n,
    incorrect_neg,
    incorrect_neu,
    incorrect_pos,
    neu_jump_df
  )

  return(count_row)
}

get_precision_row <- function(confusion_df) {
  total_n <- sum(confusion_df$value)

  tp <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    group_by(y_true) |>
    filter(y_true == y_pred) |>
    summarise(tp = sum(value)) |>
    rename(classification = y_true)

  tn <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    group_by(y_true) |>
    filter(y_true != y_true) |>
    summarise(tp = sum(value)) |>
    rename(classification = y_true)

  fn <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    group_by(y_true) |>
    filter(y_true != y_pred) |>
    summarise(fn = sum(value)) |>
    rename(classification = y_true)

  fp <- confusion_df |>
    mutate(
      y_pred = as.character(y_pred),
      y_true = as.character(y_true)
    ) |>
    group_by(y_pred) |>
    filter(y_pred != y_true) |>
    summarise(fp = sum(value)) |>
    rename(classification = y_pred)

  # join fp and tp
  fp_tp_fn <- tp |>
    left_join(fn, by = "classification") |>
    left_join(fp, by = "classification")

  # May create 0 division but we will replace this with 0 at the end
  fp_tp_fn[is.na(fp_tp_fn)] <- 0

  fp_tp_fn_tn <- fp_tp_fn |>
    mutate(
      total_n = total_n,
      class_n = tp + fn,
      tn = total_n - (tp + fp + fn)
    )

  # accuracy calculated here would be per class and != total accuracy since
  # denom is diff per class
  scores_df <- fp_tp_fn_tn |>
    mutate(
      precision = tp / (tp + fp),
      recall = tp / (tp + fn),
      specificity = tn / (tn + fp),
      f1 = tp / (tp + (1 / 2) * (fp + fn))
    )

  # Assumes that NA values are due to no predictions for a particular class
  scores_df[is.na(scores_df)] <- 0

  return(scores_df)
}

append_result_df <- function(input_df, output_df, fold,
                             model_name, prompt, country,
                             run = "none") {
  input_df$fold <- fold
  input_df$model_name <- model_name
  input_df$prompt <- prompt
  input_df$country <- country
  input_df$run <- run

  output_df <- output_df |>
    rbind(input_df)

  return(output_df)
}

evaluate_confusion <- function(confusion_input, counts_df, scores_df,
                               fold, model_name, prompt, country,
                               run = "none") {
  confusion_df <- get_confusion_df(confusion_input)
  confusion_mat_plot <- plot_confusion_matrix(confusion_df)

  counts <- get_count_row(confusion_df)
  counts_df <- append_result_df(counts, counts_df,
    fold = fold, model_name = model_name,
    prompt = prompt, country = country, run = run
  )

  scores <- get_precision_row(confusion_df)
  scores_df <- append_result_df(scores, scores_df,
    fold = fold, model_name = model_name,
    prompt = prompt, country = country, run = run
  )

  list(
    confusion_df = confusion_df, confusion_mat_plot = confusion_mat_plot,
    counts_df = counts_df, scores_df = scores_df
  )
}

save_result <- function(input_df, output_name, results_class) {
  filename <- paste0(output_name, "_", results_class, ".csv")
  dir.create(file.path("outputs"), showWarnings = FALSE)
  input_df |>
    write_csv(file.path("outputs", filename))
}
# # *============================================================================*
