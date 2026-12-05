# *=================================== RQ1 ====================================*
# *---------------------------------- Setup -----------------------------------*
library(orderly)
library(ggplot2)
library(dplyr)
library(ggtext)
library(tidyr)

orderly_shared_resource(
  "load_data.R",
  "plotting.R",
  "prompt_labels.R"
)

source("load_data.R")
source("plotting.R")
source("prompt_labels.R")

orderly_artefact(
  description = "Results for RQ1",
  c(
    "outputs/tables/apx_tab_21_RQ1_all_model_results.tex",
    "outputs/figures/fig_1_RQ1_stacked_scores_plot.pdf",
    "outputs/tables/apx_tab_18_RQ1_vader_lexicon_comparison.tex",
    "outputs/tables/apx_tab_19_RQ1_best_model_no_NL_PL_results.tex",
    "outputs/tables/apx_tab_20_RQ1_predicted_props.tex",
    "outputs/tables/tab_3_RQ1_best_model_results.tex"
  )
)

dir.create(file.path("outputs", "tables"),
  recursive = TRUE, showWarnings = FALSE
)
dir.create(file.path("outputs", "figures"),
  recursive = TRUE, showWarnings = FALSE
)
# *----------------------------- Data preparation -----------------------------*
scores_table_df <- scores_df |>
  format_promt_model_name(format_model_name)
counts_table_df <- counts_df |>
  format_promt_model_name(format_model_name)

class_counts <- scores_table_df |>
  mutate(class_n = tp + fn) |>
  select(-c(tp, fn, fp, total_n, tn, precision, recall, specificity, f1)) |>
  pivot_wider(names_from = classification, values_from = class_n)

counts_table_df <- counts_table_df |>
  ungroup() |>
  mutate(model_name_prompt = ifelse(prompt != "-",
    paste(model_name, prompt, sep = "\n"),
    model_name
  ))

counts_df_summary <- counts_table_df |>
  left_join(class_counts) |>
  group_by(model_name, prompt, model_name_prompt, country, fold) |>
  summarise(
    incorrect_n = mean(incorrect_n),
    negative = mean(negative),
    neutral = mean(neutral),
    positive = mean(positive),
    negative_positive = mean(negative_positive),
    positive_negative = mean(positive_negative)
  ) |>
  group_by(model_name, prompt, model_name_prompt) |>
  summarise(
    incorrect_n = sum(incorrect_n),
    n_negative = sum(negative),
    n_positive = sum(positive),
    n_neutral = sum(neutral),
    negative_positive = sum(negative_positive),
    positive_negative = sum(positive_negative),
    total_n = n_negative + n_positive + n_neutral,
    total_jump_pers = (negative_positive + positive_negative) / total_n,
    alternative = (negative_positive + positive_negative) / incorrect_n
  ) |>
  select(-c(
    incorrect_n, n_negative, n_positive,
    negative_positive, positive_negative, alternative
  ))


scores_table_df <- scores_table_df |>
  mutate(model_name_prompt = ifelse(prompt != "-",
    paste(model_name, prompt, sep = "\n"),
    model_name
  ))

scores_df_summary <- scores_table_df |>
  group_by(model_name, prompt, model_name_prompt) |>
  summarise(
    f1 = mean(f1, na.rm = T),
    accuracy = sum(tp, na.rm = T) / (sum(tp, na.rm = T) + sum(fn, na.rm = T)),
    precision = mean(precision, na.rm = T),
    recall = mean(recall, na.rm = T),
    specificity = mean(specificity, na.rm = T)
  ) |>
  arrange(desc(f1))

scores_counts_df_summary <- scores_df_summary |>
  left_join(counts_df_summary)

# *--------------------------------- Figures ----------------------------------*
# Main text Figure 1: stacked scores plot
scores_counts_best_df <- scores_counts_df_summary |>
  group_by(model_name) |>
  top_n(1, f1) |>
  arrange(desc(f1))

model_prompt_name_vec <- scores_counts_best_df |>
  ungroup() |>
  distinct(model_name_prompt) |>
  pull()

model_name_vec <- scores_counts_best_df |>
  ungroup() |>
  distinct(model_name) |>
  pull()

scores_vec <- scores_counts_best_df |>
  pull(f1)

scores_to_investigate_df <- scores_table_df |>
  filter(model_name_prompt %in% model_prompt_name_vec)

names_to_wrap <- (model_prompt_name_vec %in%
  c(
    "Twitter XLM-RoBERTa (large)[fine-tuned]",
    "Twitter XLM-RoBERTa (base-sentiment)[fine-tuned]"
  ))

neat_model_prompt_names <- model_prompt_name_vec
neat_model_prompt_names[names_to_wrap] <- str_wrap(
  model_prompt_name_vec[names_to_wrap],
  width = 30
)

stacked_labels <- list()

stacked_labels <- c(
  "VADER" = "VADER",
  "Twitter XLM-RoBERTa (base-sentiment)" = '"XLM-"*T[SENT]*""',
  "Twitter XLM-RoBERTa (base-sentiment)[fine-tuned]" = '"XLM-"*T[SENT]^FT',
  "Bernice [fine-tuned]" = '"Bernic"*e^FT',
  "Twitter XLM-RoBERTa (large)[fine-tuned]" = '"XLM-"*T[LARGE]^FT',
  "Llama 3 8B" = '"Llama 3 8B "*A^d',
  "GPT-4o mini" = '"GPT-4o mini "*A^d',
  "Llama 3.1 8B" = '"Llama 3.1 8B "*A[en]^d',
  "Mistral v0.3 7B" = '"Mistral v0.3 7B "*A[en]^d',
  "Mistral v0.3 7B [fine-tuned]" = '"Mistral v0."*3^FT*" 7B "*A[en]^d',
  "Llama 3 8B [fine-tuned]" = '"Llama "*3^FT*" 8B "*A[en]^d',
  "Mean" = "Mean"
)

mean_scores_df <- scores_to_investigate_df |>
  group_by(classification, country) |>
  summarise(
    model_name_prompt = "Mean",
    model_name = "Mean",
    f1 = mean(f1, na.rm = T) * 1 / 3
  )

mean_order <- mean_scores_df |>
  group_by(country) |>
  summarise(f1 = sum(f1)) |>
  arrange(desc(f1)) |>
  pull(country)

stacked_scores_plot <- scores_to_investigate_df |>
  group_by(model_name_prompt, model_name, country, classification) |>
  summarise(f1 = mean(f1, na.rm = T) * 1 / 3) |>
  rbind(mean_scores_df) |>
  mutate(
    model_name_prompt = factor(model_name_prompt,
      levels = c(model_prompt_name_vec, "Mean"),
      labels = c(
        neat_model_prompt_names,
        "Mean"
      )
    ),
    model_name = factor(model_name,
      levels = c(model_name_vec, "Mean"),
      labels = c(
        model_name_vec,
        "Mean"
      )
    ),
    country = factor(country,
      levels = mean_order
    ),
    classification = stringr::str_to_title(classification)
  ) |>
  ggplot(aes(x = country, y = f1, color = classification, fill = classification)) +
  geom_bar(position = "stack", stat = "identity") +
  facet_wrap(~model_name, labeller = as_labeller(stacked_labels, label_parsed)) +
  scale_x_discrete(labels = language_only_labeller) +
  guides(
    color = guide_legend(title = "Classification"),
    fill = guide_legend(title = "Classification")
  ) +
  labs(x = "Language", y = "F1")

stacked_scores_plot <- stacked_scores_plot |>
  format_gg_plot(cpal = NA, text_increase = 10, strip_increase = 9) +
  theme(
    axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1),
    axis.title.x = element_text(margin = margin(t = 10, r = 0, b = 0, l = 0))
  ) +
  ggsci::scale_color_npg() +
  ggsci::scale_fill_npg()

ggsave(file.path("outputs", "figures", "fig_1_RQ1_stacked_scores_plot.pdf"),
  plot = stacked_scores_plot,
  height = 2580, width = 3160,
  units = "px", dpi = 200, device = cairo_pdf
)

# *---------------------------------- Tables ----------------------------------*
# Appendix Table 21: all model results
output_tex <- scores_counts_df_summary |>
  select(-c(model_name_prompt, specificity)) |>
  format_latex_model_name() |>
  xtable::xtable(type = "latex") |>
  toLatex(
    include.rownames = FALSE,
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(output_tex,
  file = file.path("outputs", "tables", "apx_tab_21_RQ1_all_model_results.tex")
)

# Appendix Table 18: VADER english lexicon vs country specific comparison
orderly_dependency(
  "process_sentiment_results", "latest",
  c(
    "scores_lexicon_country.csv" = file.path(
      "outputs",
      "scores_lexicon_country.csv"
    ),
    "counts_lexicon_country.csv" = file.path(
      "outputs",
      "counts_lexicon_country.csv"
    )
  )
)

vader_country_scores_df <- read_csv("scores_lexicon_country.csv")
vader_country_counts_df <- read_csv("counts_lexicon_country.csv")

vader_comparison_langs <- c("DE", "FR", "IT", "PT")
vader_comparison_lang_names <- c(
  DE = "German", FR = "French", IT = "Italian", PT = "Portuguese"
)

summarise_vader_comparison <- function(input_scores_df, input_counts_df,
                                       by_language) {
  input_scores_df <- input_scores_df |>
    filter(country %in% vader_comparison_langs)
  input_counts_df <- input_counts_df |>
    filter(country %in% vader_comparison_langs)

  group_var <- if (by_language) quote(country) else quote(dummy)
  input_scores_df <- input_scores_df |> mutate(dummy = "Total")
  input_counts_df <- input_counts_df |> mutate(dummy = "Total")

  scores_summary <- input_scores_df |>
    group_by(!!group_var) |>
    summarise(
      f1 = mean(f1, na.rm = TRUE),
      accuracy = sum(tp, na.rm = TRUE) / (sum(tp, na.rm = TRUE) + sum(fn, na.rm = TRUE)),
      precision = mean(precision, na.rm = TRUE),
      recall = mean(recall, na.rm = TRUE)
    ) |>
    rename(language = !!group_var)

  counts_summary <- input_counts_df |>
    group_by(!!group_var) |>
    summarise(
      crossover = (sum(negative_positive) + sum(positive_negative)) / sum(total_n)
    ) |>
    rename(language = !!group_var)

  combined_summary <- scores_summary |>
    left_join(counts_summary, by = "language")

  return(combined_summary)
}

vader_baseline_scores_input <- scores_table_df |>
  filter(model_name == "VADER")
vader_baseline_counts_input <- counts_table_df |>
  filter(model_name == "VADER")

vader_baseline_summary <- summarise_vader_comparison(
  vader_baseline_scores_input, vader_baseline_counts_input,
  by_language = TRUE
) |>
  rbind(
    summarise_vader_comparison(
      vader_baseline_scores_input, vader_baseline_counts_input,
      by_language = FALSE
    ) |> mutate(language = "Total")
  )

vader_country_lexicon_summary <- summarise_vader_comparison(
  vader_country_scores_df, vader_country_counts_df,
  by_language = TRUE
) |>
  rbind(
    summarise_vader_comparison(
      vader_country_scores_df, vader_country_counts_df,
      by_language = FALSE
    ) |> mutate(language = "Total")
  )

format_vader_comparison_cell <- function(value, diff) {
  sprintf("%.2f (%+.2f)", value, diff)
}

vader_comparison_df <- vader_country_lexicon_summary |>
  left_join(vader_baseline_summary, by = "language", suffix = c("", "_baseline")) |>
  mutate(is_total = language == "Total") |>
  arrange(is_total, desc(f1))

vader_comparison_tex <- vader_comparison_df |>
  transmute(
    Language = ifelse(language == "Total", "Total", vader_comparison_lang_names[language]),
    F1 = format_vader_comparison_cell(f1, f1 - f1_baseline),
    Accuracy = format_vader_comparison_cell(accuracy, accuracy - accuracy_baseline),
    Precision = format_vader_comparison_cell(precision, precision - precision_baseline),
    Recall = format_vader_comparison_cell(recall, recall - recall_baseline),
    Crossover = format_vader_comparison_cell(crossover, crossover - crossover_baseline)
  ) |>
  xtable::xtable(
    type = "latex",
    align = c("l", "|l|", "r|", "r|", "r|", "r|", "r|")
  ) |>
  toLatex(
    include.rownames = FALSE,
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(vader_comparison_tex, file = file.path(
  "outputs", "tables", "apx_tab_18_RQ1_vader_lexicon_comparison.tex"
))

# Appendix Table 19: Llama 3.1 support comparison
counts_no_NL_PL_df <- counts_table_df |>
  filter(!country %in% c("PL", "NL")) |>
  group_by(model_name, prompt, country, fold) |>
  summarise(
    total_n = mean(total_n),
    negative_positive = mean(negative_positive),
    positive_negative = mean(positive_negative)
  ) |>
  group_by(model_name, prompt) |>
  summarise(
    total_n = sum(total_n),
    negative_positive = sum(negative_positive),
    positive_negative = sum(positive_negative),
    total_jump_pers = (negative_positive + positive_negative) / total_n
  ) |>
  select(model_name, prompt, total_jump_pers)

scores_no_NL_PL_df <- scores_table_df |>
  filter(!country %in% c("PL", "NL")) |>
  group_by(model_name, prompt) |>
  summarise(
    f1 = mean(f1, na.rm = T),
    accuracy = sum(tp, na.rm = T) / (sum(tp, na.rm = T) + sum(fp, na.rm = T)),
    precision = mean(precision, na.rm = T),
    recall = mean(recall, na.rm = T),
    specificity = mean(specificity, na.rm = T)
  )

scores_no_NL_PL_best_df <- scores_no_NL_PL_df |>
  group_by(model_name) |>
  top_n(1, f1) |>
  arrange(desc(f1))

scores_counts_no_NL_PL_best_tex <- scores_no_NL_PL_best_df |>
  left_join(counts_no_NL_PL_df) |>
  format_latex_model_name() |>
  xtable::xtable(type = "latex", digits = 2) |>
  toLatex(
    include.rownames = FALSE,
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(scores_counts_no_NL_PL_best_tex, file = file.path(
  "outputs",
  "tables",
  "apx_tab_19_RQ1_best_model_no_NL_PL_results.tex"
))

# Appendix Table 20: predicted proportions
predicted_props <- scores_to_investigate_df |>
  group_by(model_name, prompt, model_name_prompt, country, fold, classification) |>
  summarise(
    total_n = mean(total_n),
    tp = mean(tp),
    fp = mean(fp),
    tn = mean(tn),
    fn = mean(fn)
  ) |>
  group_by(model_name, prompt, model_name_prompt, classification) |>
  mutate(model_name = factor(model_name,
    levels = model_name_vec,
    labels = model_name_vec
  )) |>
  summarise(
    total_n = sum(total_n),
    tp = sum(tp),
    fp = sum(fp)
  ) |>
  group_by(model_name, prompt, classification) |>
  summarise(percentage = sum(tp + fp) / total_n) |>
  pivot_wider(
    names_from = "classification",
    values_from = "percentage"
  ) |>
  format_latex_model_name() |>
  xtable::xtable(type = "latex", digits = 2) |>
  toLatex(
    include.rownames = FALSE,
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(predicted_props,
  file = file.path("outputs", "tables", "apx_tab_20_RQ1_predicted_props.tex")
)

# Main text Table 3: best-per-model results
scores_counts_best_output_tex <- scores_counts_best_df |>
  select(-model_name_prompt) |>
  format_latex_model_name() |>
  xtable::xtable(type = "latex") |>
  toLatex(
    include.rownames = FALSE,
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(scores_counts_best_output_tex,
  file = file.path("outputs", "tables", "tab_3_RQ1_best_model_results.tex")
)

# *--------------------------------- Analysis ---------------------------------*
# Everything below is not written to any figure/table, but may be used to
# inform text in the paper
# Overall average F1 by model type
scores_counts_best_df |>
  mutate(model_type = case_when(
    model_name == "VADER" ~ "Lexicon",
    # model_name == "GPT-4o mini" ~ "LLM (closed source)",
    model_name == "Bernice [fine-tuned]" ~ "Encoder",
    grepl("XLM-RoBERTa", model_name) ~ "Encoder",
    TRUE ~ "LLM"
  )) |>
  group_by(model_type) |>
  summarise(
    sd = sd(f1),
    f1 = mean(f1)
  ) |>
  print()

# VADER positive/negative misclassification rate vs. the next closest model
scores_counts_best_df |>
  ungroup() |>
  arrange(desc(total_jump_pers)) |>
  summarise(
    vader = total_jump_pers[model_name == "VADER"],
    next_closest_model = model_name[model_name != "VADER"][1],
    next_closest = total_jump_pers[model_name != "VADER"][1],
    ratio = vader / next_closest
  ) |>
  print()


# Off-the-shelf Llama model comparison
scores_df_summary |>
  filter(grepl("Llama", model_name)) |>
  filter(!grepl("fine-tuned", model_name)) |>
  group_by(model_name) |>
  summarise(
    f1 = mean(f1, na.rm = T),
    accuracy = mean(accuracy),
    precision = mean(precision, na.rm = T),
    recall = mean(recall, na.rm = T),
    specificity = mean(specificity, na.rm = T)
  ) |>
  print()

# Variability across classification
scores_to_investigate_df |>
  group_by(model_name, country, classification) |>
  summarise(f1 = mean(f1, na.rm = T)) |>
  group_by(classification) |>
  summarise(
    sd = sd(f1),
    f1 = mean(f1)
  ) |>
  print()

#  Variability across countries
scores_to_investigate_df |>
  group_by(model_name, country, classification) |>
  summarise(f1 = mean(f1, na.rm = T)) |>
  group_by(country) |>
  summarise(
    sd_f1 = sd(f1, na.rm = T),
    range_lower = range(f1)[1],
    range_upper = range(f1)[2],
    full_range = range_upper - range_lower,
    f1 = mean(f1)
  ) |>
  arrange(desc(f1)) |>
  print()

# Italy performance
# XLM-T (base-sentiment) vs. (base-sentiment)[fine-tuned], and Bernice
it_models <- c(
  base = "Twitter XLM-RoBERTa (base-sentiment)",
  fine_tuned = "Twitter XLM-RoBERTa (base-sentiment)[fine-tuned]",
  bernice = "Bernice [fine-tuned]"
)

it_scores_summary <- scores_to_investigate_df |>
  filter(country == "IT", model_name %in% it_models) |>
  group_by(model_name, classification) |>
  summarise(tp = sum(tp), fp = sum(fp), fn = sum(fn), .groups = "drop") |>
  mutate(predicted = tp + fp)

it_counts_summary <- counts_table_df |>
  filter(country == "IT", model_name %in% it_models) |>
  group_by(model_name) |>
  summarise(
    negative_positive = sum(negative_positive),
    positive_negative = sum(positive_negative),
    .groups = "drop"
  )

# Misclassified as neutral: fn minus opposite-polarity misclassifications
it_neutral_df <- it_scores_summary |>
  select(model_name, classification, predicted, tp, fn) |>
  pivot_wider(names_from = classification, values_from = c(predicted, tp, fn)) |>
  left_join(it_counts_summary, by = "model_name") |>
  mutate(
    pos_as_neutral = fn_positive - positive_negative,
    neg_as_neutral = fn_negative - negative_positive
  )

it_base <- filter(it_neutral_df, model_name == it_models[["base"]])
it_ft <- filter(it_neutral_df, model_name == it_models[["fine_tuned"]])

# Overall neutral tweets
print(round(it_ft$predicted_neutral / it_base$predicted_neutral - 1, 2))
# positive tweets misclassified as neutral
print(round(it_ft$pos_as_neutral / it_base$pos_as_neutral - 1, 2))
# negative tweets misclassified as neutral
print(round(it_ft$neg_as_neutral / it_base$neg_as_neutral - 1, 2))

# Positive tweets misclassified (fine-tuned models), and share as neutral
it_neutral_df |>
  filter(model_name != it_models[["base"]]) |>
  transmute(
    model_name,
    pct_misclassified = round(fn_positive / (tp_positive + fn_positive) * 100),
    pct_as_neutral = round(pos_as_neutral / fn_positive * 100)
  ) |>
  print()
# *============================================================================*
