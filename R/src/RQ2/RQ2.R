# *=================================== RQ2 ====================================*
# *---------------------------------- Setup -----------------------------------*
library(dplyr)
library(ggplot2)
library(ggtext)
library(orderly)
library(stringr)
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
  description = "Results for RQ2",
  c(
    "outputs/figures/fig_2_RQ2_eng_vs_not_difference.pdf",
    "outputs/tables/tab_4_RQ2_scores_fold_static_vs_dynamic.tex",
    "outputs/figures/apx_fig_4_RQ2_prompt_rel_performance_difference_2col.pdf"
  )
)

dir.create(file.path("outputs", "tables"),
  recursive = TRUE, showWarnings = FALSE
)
dir.create(file.path("outputs", "figures"),
  recursive = TRUE, showWarnings = FALSE
)

# *----------------------------- Data preparation -----------------------------*
scores_df <- scores_df |>
  format_promt_model_name(format_model_name)

scores_prompt_lang_df <- scores_df |>
  group_by(model_name, country, prompt) |>
  filter(prompt != "-") |>
  summarise(f1 = mean(f1, na.rm = T)) |>
  mutate(
    prompt_lang = ifelse(grepl("[en]", prompt, fixed = TRUE), "English",
      "Not English"
    ),
    prompt_lang = ifelse(country == "UK", "English", prompt_lang),
    prompt = str_replace(prompt, " ?\\[en]", "")
  )

# *--------------------------------- Figures ----------------------------------*
# *------------------------- Prompt language overall --------------------------*
# Main text Figure 2: F1 difference, English vs. non-English prompts
stacked_labels <- c(
  "Llama 3 8B" = '"Llama 3 8B"',
  "GPT-4o mini" = '"GPT-4o mini"',
  "Llama 3.1 8B" = '"Llama 3.1 8B"',
  "Mistral v0.3 7B" = '"Mistral v0.3 7B "',
  "Mistral v0.3 7B [fine-tuned]" = '"Mistral v0."*3^FT*" 7B"',
  "Llama 3 8B [fine-tuned]" = '"Llama "*3^FT*" 8B "'
)

overall_prompt_prompt_lang_no_uk_df <- scores_prompt_lang_df |>
  filter(country != "UK") |>
  group_by(prompt, prompt_lang, model_name) |>
  summarise(f1 = mean(f1))

overall_prompt_prompt_lang_no_uk_wide_df <- overall_prompt_prompt_lang_no_uk_df |>
  pivot_wider(
    names_from = prompt_lang,
    values_from = f1
  ) |>
  mutate(
    pers_diff = English / `Not English` - 1,
    neg = as.factor(sign(pers_diff))
  )

overall_prompt_prompt_lang_no_uk_wide_df <- overall_prompt_prompt_lang_no_uk_wide_df |>
  mutate(model_name = factor(model_name,
    levels = c(
      "GPT-4o mini", "Llama 3.1 8B",
      "Llama 3 8B", "Llama 3 8B [fine-tuned]",
      "Mistral v0.3 7B", "Mistral v0.3 7B [fine-tuned]"
    ),
    labels = c(
      "GPT-4o mini", "Llama 3.1 8B",
      "Llama 3 8B", "Llama 3 8B [fine-tuned]",
      "Mistral v0.3 7B", "Mistral v0.3 7B [fine-tuned]"
    )
  ))

mean_pers_df <- overall_prompt_prompt_lang_no_uk_wide_df |>
  group_by(model_name) |>
  summarise(
    eng_sd = sd(pers_diff),
    pers_diff = mean(pers_diff),
    neg = as.factor(sign(pers_diff))
  ) |>
  mutate(pers_diff_label = paste0(
    "mu==",
    ifelse(round(pers_diff, 2) == 0,
      round(pers_diff, 4),
      round(pers_diff, 2)
    ),
    "~~sigma==", round(eng_sd, 2)
  ))

# Overall English vs. non-English F1 difference across all models and
# Used in Section 5.2
overall_prompt_lang_no_uk_df <- overall_prompt_prompt_lang_no_uk_wide_df |>
  ungroup() |>
  summarise(
    sd_pers_diff = sd(pers_diff),
    mean_pers_diff = mean(pers_diff)
  )

print(overall_prompt_lang_no_uk_df)

eng_vs_not_plot <- overall_prompt_prompt_lang_no_uk_wide_df |>
  mutate(prompt = str_wrap(prompt, width = 10)) |>
  ggplot(aes(y = pers_diff, x = prompt, color = neg, fill = neg)) +
  geom_bar(stat = "identity", position = "dodge") +
  geom_text(
    data = mean_pers_df,
    mapping = aes(x = 2.15, y = 0.27, label = pers_diff_label),
    fontface = "bold",
    size = 8,
    parse = TRUE
  ) +
  facet_wrap(~model_name,
    ncol = 3,
    labeller = as_labeller(stacked_labels, label_parsed)
  ) +
  labs(
    y = expression(frac("F1"[English] - "F1"[Country], "F1"[Country])),
    x = "Prompt"
  ) +
  geom_hline(yintercept = 0, linetype = "dashed")

eng_vs_not_plot <- eng_vs_not_plot |>
  format_gg_plot(text_increase = 8, strip_increase = 8, cpal = "imp_green") +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1),
    axis.title.x = element_text(margin = margin(t = 20, r = 0, b = 0, l = 0))
  ) +
  scale_color_manual(values = c("#E64B35", "#00A087")) +
  scale_fill_manual(values = c("#E64B35", "#00A087"))


ggsave(file.path("outputs", "figures", "fig_2_RQ2_eng_vs_not_difference.pdf"),
  plot = eng_vs_not_plot,
  height = 2090, width = 3160,
  units = "px", dpi = 200, device = cairo_pdf
)

# *------------------------------ Prompt overall ------------------------------*
# Appendix Figure 4: relative prompt performance vs. zero-shot
# no lang
overall_prompt_df <- scores_prompt_lang_df |>
  group_by(model_name, prompt) |>
  summarise(f1 = mean(f1))

overall_prompt_df <- overall_prompt_df |>
  mutate(model_name = factor(model_name,
    levels = c(
      "GPT-4o mini", "Llama 3.1 8B",
      "Llama 3 8B", "Llama 3 8B [fine-tuned]",
      "Mistral v0.3 7B", "Mistral v0.3 7B [fine-tuned]"
    ),
    labels = c(
      "GPT-4o mini", "Llama 3.1 8B",
      "Llama 3 8B", "Llama 3 8B [fine-tuned]",
      "Mistral v0.3 7B", "Mistral v0.3 7B [fine-tuned]"
    )
  ))

overall_prompt_rel_pers_df <- overall_prompt_df |>
  group_by(model_name) |>
  mutate(
    prompt_pers_diff = f1 / f1[prompt == "Zero-shot"] - 1,
    prompt_neg = as.factor(sign(prompt_pers_diff))
  )


relative_prompt_performance <- overall_prompt_rel_pers_df |>
  filter(prompt != "Zero-shot") |>
  mutate(prompt = str_wrap(prompt, width = 10)) |>
  ggplot(aes(
    y = prompt_pers_diff, x = prompt,
    color = prompt_neg, fill = prompt_neg
  )) +
  geom_bar(stat = "identity", position = "dodge") +
  facet_wrap(~model_name,
    ncol = 2,
    labeller = as_labeller(stacked_labels, label_parsed)
  ) +
  labs(
    y = expression(frac("F1"[Prompt] - "F1"["Zero-shot"], "F1"["Zero-shot"])),
    x = "Prompt"
  ) +
  ylim(c(0, 0.25)) +
  geom_hline(yintercept = 0, linetype = "dashed")

relative_prompt_performance <- relative_prompt_performance |>
  format_gg_plot(text_increase = 8, strip_increase = 8, cpal = "imp_green") +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1),
    axis.title.x = element_text(margin = margin(t = 20, r = 0, b = 0, l = 0))
  ) +
  scale_color_manual(values = c("#00A08A", "#FF0000")) +
  scale_fill_manual(values = c("#00A08A", "#FF0000"))

ggsave(
  file.path(
    "outputs", "figures",
    "apx_fig_4_RQ2_prompt_rel_performance_difference_2col.pdf"
  ),
  plot = relative_prompt_performance,
  height = 2560, width = 2860,
  units = "px", dpi = 200, device = cairo_pdf
)

# *---------------------------------- Tables ----------------------------------*
# Main text Table 4: static vs. dynamic F1 variability
# *====================== Static vs. Dynamic variability ======================*
orderly_dependency(
  "process_sentiment_results",
  "latest",
  c(
    "repeat_run_scores_multiple_tweets_prompt.csv" = file.path(
      "outputs",
      "repeat_run_scores_multiple_tweets_prompt.csv"
    ),
    "scores_rq2_multiple_tweets_prompt.csv" = file.path(
      "outputs",
      "scores_rq2_multiple_tweets_prompt.csv"
    ),
    "repeat_run_scores_rq2_multiple_tweets_prompt.csv" = file.path(
      "outputs",
      "repeat_run_scores_rq2_multiple_tweets_prompt.csv"
    )
  )
)

orderly_shared_resource("tweets_per_fold.json")

# Folds:
# For each run/fold only evaluate the eval fold
new_scores_rq2_df <- read_csv("scores_rq2_multiple_tweets_prompt.csv",
  show_col_types = FALSE
)
new_scores_rq2_df <- new_scores_rq2_df |>
  format_promt_model_name(format_model_name)

scores_fold_df <- scores_df |>
  filter(prompt %in% c(
    "Annotation (dynamic)", "Annotation (dynamic)[en]",
    "Few-shot (dynamic)", "Few-shot (dynamic)[en]"
  )) |>
  rbind(new_scores_rq2_df)

scores_fold_df <- scores_fold_df |>
  mutate(
    prompt_lang = ifelse(grepl("[en]", prompt, fixed = TRUE),
      "English",
      "Not English"
    ),
    prompt_lang = ifelse(country == "UK", "English", prompt_lang),
    prompt_short = str_replace(prompt, " ?\\[en]", ""),
    static = ifelse(grepl("Zero|static", prompt, TRUE), "static", "dynamic"),
    prompt_base = str_replace(prompt, " \\(static\\)", ""),
    prompt_base = str_replace(prompt_base, " \\(dynamic\\)", "")
  )

# Summarise classification
scores_fold_reduced_df <- scores_fold_df |>
  filter(!grepl("Zero", prompt, TRUE)) |>
  group_by(
    model_name, prompt, prompt_short, prompt_base, prompt_lang,
    country, fold, static
  ) |>
  summarise_at(vars(-classification, -run), mean)

# Repeat run:
# All prompts without the ids used in each few shot fold
repeat_run_scores_df <- read_csv("repeat_run_scores_multiple_tweets_prompt.csv",
  show_col_types = FALSE
)
repeat_run_rq2_scores_df <- read_csv("repeat_run_scores_rq2_multiple_tweets_prompt.csv",
  show_col_types = FALSE
)

repeat_run_df <- repeat_run_scores_df |>
  rbind(repeat_run_rq2_scores_df)

repeat_run_df <- repeat_run_df |>
  format_promt_model_name(format_model_name)

repeat_run_df <- repeat_run_df |>
  mutate(
    prompt_lang = ifelse(grepl("[en]", prompt, fixed = TRUE),
      "English",
      "Not English"
    ),
    prompt_lang = ifelse(country == "UK", "English", prompt_lang),
    prompt_short = str_replace(prompt, " ?\\[en]", ""),
    static = ifelse(grepl("Zero|static", prompt, TRUE), "static", "dynamic"),
    prompt_base = str_replace(prompt, " \\(static\\)", ""),
    prompt_base = str_replace(prompt_base, " \\(dynamic\\)", "")
  )

repeat_run_reduced_df <- repeat_run_df |>
  filter(!grepl("Zero", prompt, TRUE)) |>
  group_by(
    model_name, prompt, prompt_short, prompt_base, prompt_lang,
    country, fold, static
  ) |>
  summarise_at(vars(-classification, -run), mean)

repeat_run_reduced_df |>
  group_by(model_name, prompt, country, static) |> # SD across folds per country, prompt, model
  summarise(
    sd_f1 = sd(f1),
    f1 = mean(f1)
  ) |>
  group_by(model_name, static) |>
  summarise(
    mean_f1 = mean(f1, na.rm = T),
    mean_sd_f1 = mean(sd_f1, na.rm = T)
  )
# *----------------------------- Fold variability -----------------------------*
# Static vs. dynamic
scores_fold_static_vs_dynamic_df <-
  scores_fold_reduced_df |>
  group_by(model_name, prompt, country, static) |> # SD across folds per country, prompt, model
  summarise(
    sd_f1 = sd(f1),
    f1 = mean(f1)
  ) |>
  group_by(model_name, static) |>
  summarise(
    mean_f1 = mean(f1, na.rm = T),
    mean_sd_f1 = mean(sd_f1, na.rm = T)
  )

scores_fold_static_vs_dynamic_tex <- scores_fold_static_vs_dynamic_df |>
  select(-mean_f1) |>
  pivot_wider(values_from = mean_sd_f1, names_from = static) |>
  xtable::xtable(type = "latex", digits = 3) |>
  toLatex(
    include.rownames = FALSE,
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(scores_fold_static_vs_dynamic_tex,
  file = file.path("outputs", "tables", "tab_4_RQ2_scores_fold_static_vs_dynamic.tex")
)
# *============================================================================*
