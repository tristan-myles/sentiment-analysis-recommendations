# *=================================== RQ3 ====================================*
# *---------------------------------- Setup -----------------------------------*
library(dplyr)
library(ggpattern)
library(ggplot2)
library(orderly)
library(readr)
library(stringr)

orderly_shared_resource(
  "load_data.R",
  "plotting.R",
  "prompt_labels.R"
)
source("plotting.R")
source("prompt_labels.R")

orderly_resource(c(
  "prompt_length.csv",
  "token_usage.csv"
))

orderly_dependency(
  "process_timing",
  "latest",
  c(
    "timings.csv" = "timings.csv",
    "fine_tuned_times.csv" = "fine_tuned_times.csv"
  )
)

orderly_artefact(
  description = "Results for RQ3",
  c(
    "outputs/figures/fig_3_RQ3_timing_overall.pdf",
    "outputs/figures/apx_fig_5_RQ3_output_length.pdf",
    "outputs/figures/apx_fig_6_RQ3_prompt_length_timing.pdf",
    "outputs/tables/tab_13_RQ3_aws_cost.tex",
    "outputs/tables/tab_14_RQ3_cgpt_cost.tex"
  )
)

dir.create(file.path("outputs", "figures"),
  recursive = TRUE, showWarnings = FALSE
)
dir.create(file.path("outputs", "tables"),
  recursive = TRUE, showWarnings = FALSE
)

# *--------------------------------- Figures ----------------------------------*
# Main text Figure 3: overall wall time by model
# Data preparation
timing_df <- read_csv("timings.csv",
  show_col_types = FALSE
)

timing_df <- timing_df |>
  mutate(model_cat = case_when(
    model_class == "chatgpt" ~ "LLM",
    model_class == "llama" ~ "LLM",
    model_class == "mistral" ~ "LLM",
    model_class == "encoder" ~ "Encoder",
    model_class == "lexicon" ~ "Lexicon"
  ))

timing_df <- timing_df |>
  rename(model_name = model_id)

timing_df <- timing_df |>
  format_promt_model_name(format_model_name)

# Reduce fold
timing_df <- timing_df |>
  group_by(
    model_name, model_class, model_cat, prompt,
    english_variant, run_number
  ) |>
  summarise(
    wall_time_seconds = sum(wall_time_seconds),
    cpu_time_seconds = sum(cpu_time_seconds)
  )

# Reduce run
timing_reduced_df <- timing_df |>
  group_by(model_name, model_class, model_cat, prompt, english_variant) |>
  summarise(
    wall_time_seconds = mean(wall_time_seconds),
    cpu_time_seconds = mean(cpu_time_seconds)
  )

timing_reduced_df <- timing_reduced_df |>
  mutate(
    wall_time_seconds = ifelse(grepl("dynamic", prompt, TRUE) &
      !grepl("fine-tuned", model_name, TRUE),
    wall_time_seconds / 5, wall_time_seconds
    ),
    cpu_time_seconds = ifelse(grepl("dynamic", prompt, TRUE) &
      !grepl("fine-tuned", model_name, TRUE),
    cpu_time_seconds / 5, cpu_time_seconds
    )
  )

format_duration <- function(d) {
  if (d >= 60 && d < 3600) {
    mins <- d %/% 60
    return(paste0(mins, "m"))
  } else if (d >= 3600) {
    hrs <- d %/% 3600
    mins <- (d %% 3600) %/% 60
    if (mins > 0) {
      return(paste0(hrs, "h", mins, "m"))
    } else {
      return(paste0(hrs, "h"))
    }
  } else {
    return(paste(d, "s"))
  }
}


# Figure
timing_overall_input_df <- timing_reduced_df |>
  ungroup() |>
  filter(model_name %in% c(
    "Bernice [fine-tuned]",
    "Twitter XLM-RoBERTa (base-sentiment)",
    "Twitter XLM-RoBERTa (base-sentiment)[fine-tuned]",
    "Twitter XLM-RoBERTa (large)[fine-tuned]",
    "VADER"
  ) |
    model_name %in% c(
      "Llama 3 8B [fine-tuned]",
      "Llama 3.1 8B",
      "Mistral v0.3 7B [fine-tuned]",
      "Mistral v0.3 7B"
    ) & prompt == "Annotation (dynamic)" & english_variant == TRUE |
    model_name %in% c(
      "Llama 3 8B",
      "GPT-4o mini"
    ) & prompt == "Annotation (dynamic)" & english_variant == FALSE)

timing_overall_labels <- list(
  "Mistral v0.3 7B" = "Mistral v0.3 7B",
  "Llama 3.1 8B" = "Llama 3.1 8B",
  "Llama 3 8B" = "Llama 3 8B",
  "GPT-4o mini" = "GPT-4o mini",
  "Mistral v0.3 7B [fine-tuned]" = quote("Mistral v0.3"^"FT" ~ "7B"),
  "Llama 3 8B [fine-tuned]" = quote("Llama 3"^"FT" ~ "8B"),
  "VADER" = "VADER",
  "Twitter XLM-RoBERTa (large)[fine-tuned]" = quote("XLM-T"["LARGE"]^"FT"),
  "Twitter XLM-RoBERTa (base-sentiment)" = quote("XLM-T"["SENT"]),
  "Twitter XLM-RoBERTa (base-sentiment)[fine-tuned]" = quote("XLM-T"["SENT"]^"FT"),
  "Bernice [fine-tuned]" = quote("Bernice"^"FT")
)

label_timing_models <- function(breaks) {
  as.expression(unname(timing_overall_labels[breaks]))
}

timing_overall <- timing_overall_input_df |>
  arrange(desc(wall_time_seconds)) |>
  ggplot(aes(
    x = reorder(model_name, -wall_time_seconds),
    color = model_cat, fill = model_cat, y = wall_time_seconds
  )) +
  geom_bar(stat = "identity", position = "dodge", linewidth = 0.3) +
  geom_text(
    aes(label = tolower(sapply(
      wall_time_seconds,
      function(w) format_duration(round(w))
    ))),
    vjust = -0.5, color = imperial_blue, size = 7
  ) +
  scale_x_discrete(labels = label_timing_models) +
  guides(
    color = guide_legend(title = "Model class"),
    fill = guide_legend(title = "Model class")
  ) +
  labs(x = "Model name", y = "Wall time (s)") +
  ylim(c(0, 3000))

timing_overall <- timing_overall |>
  format_gg_plot(text_increase = 8, strip_increase = 8, cpal = "impNLP") +
  ggsci::scale_color_npg() +
  ggsci::scale_fill_npg() +
  theme(
    axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1),
    legend.position = c(0.89, 0.78),
    axis.title.x = element_text(margin = margin(t = 10, r = 0, b = 0, l = 0))
  )

ggsave(file.path("outputs", "figures", "fig_3_RQ3_timing_overall.pdf"),
  plot = timing_overall,
  height = 1680, width = 2160,
  units = "px", dpi = 200, device = cairo_pdf
)

# Appendix Figure 6: wall time as a function of prompt length
# Prompts - introducing more tokens:
# - Plot time as a function of prompt length (few shot - average length and average time)
# Data preparation
prompt_length <- read_csv("prompt_length.csv")

prompt_length_reduced <- prompt_length |>
  group_by(prompt) |>
  summarise(prompt_length = mean(prompt_length))

prompt_length_reduced <- prompt_length_reduced |>
  map_prompt_label()

prompt_length_reduced <- prompt_length_reduced |>
  mutate(
    static = ifelse(grepl("Zero|static", prompt, TRUE), "static", "dynamic"),
    prompt_base = str_replace(prompt, " \\(static\\)", ""),
    prompt_base = str_replace(prompt_base, " \\(dynamic\\)", "")
  )

timing_prompt_df <- timing_reduced_df |>
  filter(prompt != "None") |>
  group_by(model_name, prompt) |>
  summarise(wall_time_seconds = mean(wall_time_seconds)) |>
  left_join(prompt_length_reduced)

timing_prompt_text_df <- timing_prompt_df |>
  group_by(prompt, static) |>
  summarise(
    wall_max = max(wall_time_seconds),
    wall_time_seconds = mean(wall_time_seconds),
    prompt_length = mean(prompt_length)
  ) |>
  mutate(
    y = wall_max + 150,
    x = prompt_length,
    x = ifelse(prompt == "Few-shot (dynamic)", x + 50, x),
    y = ifelse(prompt == "Few-shot (dynamic)", y + 100, y),
    x = ifelse(prompt == "Zero-shot", x + 80, x),
    x = ifelse(prompt == "Annotation (dynamic)", x - 80, x),
    y = ifelse(prompt == "Annotation (dynamic)", y + 50, y),
    x = ifelse(prompt == "Annotation (static)", x - 80, x),
    y = ifelse(prompt == "Annotation (static)", y + 50, y),
    static = stringr::str_to_title(static)
  )

timing_prompt_df <- timing_prompt_df |>
  mutate(
    type = ifelse(grepl("\\[fine-tuned\\]", model_name),
      "fine-tuned", "off-the-shelf"
    ),
    short_model_name = str_replace(model_name, " \\[fine-tuned\\]", ""),
    static = stringr::str_to_title(static),
    short_model_name = factor(short_model_name,
      levels = c(
        "GPT-4o mini", "Llama 3 8B",
        "Mistral v0.3 7B", "Llama 3.1 8B"
      )
    )
  )

# Figure
prompt_length_timing <- timing_prompt_df |>
  ggplot(aes(x = prompt_length, y = wall_time_seconds, group)) +
  geom_line(aes(
    colour = short_model_name,
    group = interaction(short_model_name, type),
    linetype = type
  ), size = 1.25) +
  geom_point(aes(colour = short_model_name), size = 2) +
  geom_text(
    data = timing_prompt_text_df,
    aes(label = str_wrap(prompt, width = 15), y = y, x = x),
    size = 4
  ) +
  facet_wrap(~static, scales = "free_x") +
  scale_linetype_manual(
    name = "Model type",
    values = c("dashed", "solid"),
    labels = c("Fine-tuned", "Off-the-shelf")
  ) +
  guides(
    color = guide_legend(title = "Model name", nrow = 2, byrow = TRUE, order = 1),
    fill = guide_legend(title = "Model name", nrow = 2, byrow = TRUE, order = 1),
    linetype = guide_legend(nrow = 2, byrow = TRUE, order = 2)
  )

prompt_length_timing <- prompt_length_timing |>
  format_gg_plot(text_increase = 8, strip_increase = 8, cpal = "impNLP") +
  ggsci::scale_color_npg() +
  ggsci::scale_fill_npg() +
  theme(legend.key.width = unit(2.65, "lines")) +
  labs(x = "Prompt length (characters)", y = "Wall time (s)")

ggsave(file.path("outputs", "figures", "apx_fig_6_RQ3_prompt_length_timing.pdf"),
  plot = prompt_length_timing,
  height = 3180 / 2, width = 3180,
  units = "px", dpi = 200, device = cairo_pdf
)

# Appendix Figure 5: mean model output length
# Data preparation
orderly_dependency(
  "process_sentiment_results",
  "latest",
  c(
    "issues_multiple_tweets_prompt.csv" = file.path("outputs", "issues_multiple_tweets_prompt.csv"),
    "issues_fine_tuned.csv" = file.path("outputs", "issues_fine_tuned.csv"),
    "issues_annotation_long.csv" = file.path("outputs", "issues_annotation_long.csv")
  )
)

issues_llms_df <- read_csv("issues_multiple_tweets_prompt.csv")
issues_ft_df <- read_csv("issues_fine_tuned.csv")
issues_annot_long <- read_csv("issues_annotation_long.csv")

issues_llms_df$match_term <- unname(sapply(
  issues_llms_df$model_output,
  function(x) str_extract(x, "\\b(neg|nég|neu|pos|poz)\\w*\\b")[[1]][1]
))
issues_ft_df$match_term <- unname(sapply(
  issues_ft_df$model_output,
  function(x) str_extract(x, "\\b(neg|nég|neu|pos|poz)\\w*\\b")[[1]][1]
))
issues_annot_long$match_term <- unname(sapply(
  issues_annot_long$model_output,
  function(x) str_extract(x, "\\b(neg|nég|neu|pos|poz)\\w*\\b")[[1]][1]
))

issues_llms_df$type <- "llm"
issues_annot_long$type <- "al"
issues_ft_df$type <- "ft"

issues_df <- issues_llms_df |>
  rbind(
    issues_annot_long,
    issues_ft_df
  )

issues_df <- issues_df |>
  mutate(
    prompt_class = case_when(
      grepl("annotation", prompt) == TRUE ~ "annotation",
      grepl("few_shot", prompt) == TRUE ~ "few_shot",
      grepl("zero_shot", prompt) == TRUE ~ "zero_shot"
    ),
    language = case_when(
      grepl("english", prompt) == TRUE ~ "english",
      TRUE ~ "native"
    ),
    static = case_when(
      grepl("few_shot_static", prompt) == TRUE ~ "static",
      grepl("few_shot", prompt) == TRUE ~ "dynamic",
      TRUE ~ "static"
    ),
    short_model_name = str_replace(model_name, "_fine-tuned", "")
  )

prompt_len_df <- issues_df |>
  mutate(text_length = nchar(model_output)) |>
  group_by(
    model_name, country, prompt, type, prompt_class, language, static,
    short_model_name
  ) |>
  summarise(mean_text_length = mean(text_length))

# LLM responses (excl. the unrestricted annotation prompt) split by
# exact match, partial match (existing label contained in a word found),
# and no match
classification_labels <- c(
  "negativ", "neutral", "positiv", # DE
  "negativo", "neutro", "positivo", # ES, IT, PT
  "negatif", "neutre", "positif", # FR
  "negatief", "neutraal", "positief", # NL
  "negatywny", "neutralny", "pozytywny", # PL
  "negative", "neutral", "positive" # UK
)

label_match_df <- issues_df |>
  filter(type != "al") |>
  mutate(
    match_term = str_replace(tolower(match_term), "é", "e"),
    exact_match = !is.na(match_term) & match_term %in% classification_labels
  )

label_match_df |>
  summarise(
    n = n(),
    exact_prop = round(mean(exact_match) * 100, 2),
    partial_prop = round(mean(!exact_match & issue == 0) * 100, 2),
    no_label_prop = round(mean(issue == 1) * 100, 2)
  ) |>
  as.data.frame() |>
  print()

# Most common responses without an exact match
label_match_df |>
  filter(!exact_match) |>
  count(issue, model_output = tolower(model_output), sort = TRUE) |>
  print(n = 20)

# Output length variability
# Mean output length overall
prompt_len_df |>
  filter(type != "al") |>
  ungroup() |>
  select(-prompt) |>
  summarise(
    sdl = sd(mean_text_length),
    mean_text_length = mean(mean_text_length)
  ) |>
  print()

# Mean output length by prompt class/type
prompt_len_df |>
  ungroup() |>
  select(-prompt) |>
  group_by(prompt_class, type) |>
  summarise(
    sdl = sd(mean_text_length),
    mean_text_length = mean(mean_text_length)
  ) |>
  print()

# Figure data preparation
mean_model_length <- prompt_len_df |>
  ungroup() |>
  group_by(prompt_class, prompt, short_model_name, type, language) |>
  summarise(
    sdl = sd(mean_text_length),
    mean_text_length = mean(mean_text_length)
  )

# Length plot
mean_model_reduced_length <- mean_model_length |>
  group_by(prompt_class, short_model_name, type, language) |>
  summarise(
    mean_text_length = mean(mean_text_length),
    sdl = mean(sdl)
  )

mean_model_reduced_length <- mean_model_reduced_length |>
  group_by(
    prompt_class,
    short_model_name, type
  ) |>
  mutate(
    highest = mean_text_length == max(mean_text_length),
    prompt_class = ifelse(type == "al", "unrestricted_annotation", prompt_class),
    type = ifelse(type == "al", "llm", type),
    label = ifelse(highest, "first", "second"),
    type = factor(type,
      levels = c("llm", "ft"),
      labels = c(
        "Off-the-shelf",
        "Fine-tuned"
      )
    ),
    language = factor(language,
      levels = c("english", "native"),
      labels = c("English", "Country-specific")
    ),
    prompt_class = factor(prompt_class,
      levels = c("unrestricted_annotation", "annotation", "few_shot", "zero_shot"),
      labels = c(
        "Unrestricted annotation", "Annotation", "Few-shot",
        "Zero-shot"
      )
    ),
    short_model_name = factor(short_model_name,
      levels = c(
        "Mistral-7B-Instruct-v0.3",
        "Meta-Llama-3-8B-Instruct",
        "Llama-3.1-8B-Instruct",
        "gpt-4o-mini-2024-07-18"
      ),
      labels = c(
        "Mistral v0.3 7B",
        "Llama 3 8B",
        "Llama 3.1 8B",
        "GPT-4o mini"
      )
    )
  )

# Figure
# Preserve single in positiion dodge for equal size bars
output_length_plot <-
  ggplot(
    mean_model_reduced_length |>
      filter(label == "first"),
    aes(
      x = short_model_name,
      y = mean_text_length,
      color = type,
      group = type,
      fill = type
    )
  ) +
  geom_bar_pattern(
    aes(
      x = short_model_name,
      y = mean_text_length,
      pattern = language
    ),
    stat = "identity",
    position = position_dodge2(0.85),
    pattern_color = "white",
    pattern_fill = "white",
    pattern_angle = 45,
    pattern_density = 0.1,
    pattern_spacing = 0.03,
    pattern_key_scale_factor = 0.6,
  ) +
  facet_wrap(~prompt_class, scales = "free") +
  geom_bar(
    data = mean_model_reduced_length |>
      filter(label == "second"),
    aes(
      x = short_model_name,
      y = mean_text_length,
      group = type
    ),
    stat = "identity",
    position = position_dodge2(0.85)
  ) +
  guides(
    fill = guide_legend(
      title = "Model type",
      override.aes = list(pattern = "none")
    ),
    colour = guide_legend(title = "Model type"),
    pattern = guide_legend(
      title = "Language",
      override.aes = list(
        fill = "black",
        pattern_density = 0.3,
        pattern_spacing = 0.03,
        pattern_key_scale_factor = 0.4
      )
    )
  ) +
  labs(x = "Model name", y = "Mean number of output characters")

output_length_plot <- output_length_plot |>
  format_gg_plot(text_increase = 8, strip_increase = 8, cpal = "impNLP") +
  ggsci::scale_color_npg() +
  ggsci::scale_fill_npg() +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1))

ggsave(file.path("outputs", "figures", "apx_fig_5_RQ3_output_length.pdf"),
  plot = output_length_plot,
  height = 2560, width = 3540,
  units = "px", dpi = 200, device = cairo_pdf
)

# *---------------------------- AWS compute cost ------------------------------*
# Appendix Table 13: Cost estimates from AWS ec2 on-demand pricing
# https://aws.amazon.com/ec2/pricing/on-demand/ [last accessed at: 15-05-2026]
# VRAM requirements according to
# https://huggingface.co/spaces/hf-accelerate/model-memory-usage
aws_vram <- c(
  "Llama 3.1 8B" = 34,
  "Llama 3 8B" = 34,
  "Mistral v0.3 7B" = 16,
  "Twitter XLM-RoBERTa (large)[fine-tuned]" = 2.5,
  "Bernice [fine-tuned]" = 1.3,
  "Twitter XLM-RoBERTa (base-sentiment)" = 1.3
)

# Inference cost per single best prompt and
# total cost across all tweets per model
aws_cost_df <- timing_reduced_df |>
  group_by(model_name) |>
  summarise(total_wall_time_seconds = sum(wall_time_seconds)) |>
  inner_join(timing_overall_input_df, by = "model_name") |>
  filter(model_name %in% names(aws_vram)) |>
  arrange(match(model_name, names(aws_vram))) |>
  mutate(
    vram = as.character(aws_vram[model_name]),
    cost_per_hour = ifelse(model_class == "llama", 1.861, 0.526),
    i_cost = wall_time_seconds / 60 / 60 * cost_per_hour,
    t_cost = total_wall_time_seconds / 60 / 60 * cost_per_hour,
    model_name = str_remove_all(model_name, " \\d+B| ?\\[fine-tuned\\]")
  )

# Fine-tuning cost per model (total wall time across all sweep/CV trials)
fine_tuned_times_df <- read_csv("fine_tuned_times.csv",
  show_col_types = FALSE
) |>
  rename(model_name = model_id) |>
  mutate(prompt = NA_character_) |>
  format_promt_model_name(format_model_name)

ft_cost_df <- fine_tuned_times_df |>
  ungroup() |>
  mutate(
    model_name = str_remove_all(model_name, " \\d+B| ?\\[fine-tuned\\]"),
    cost_time = wall_time_seconds / 60 / 60,
    cost_per_hour = ifelse(model_class == "llm", 1.861, 0.526),
    ft_cost = cost_time * cost_per_hour
  ) |>
  select(model_name, ft_cost)

output_tex <- aws_cost_df |>
  left_join(ft_cost_df, by = "model_name") |>
  format_latex_model_name() |>
  mutate(across(
    c(i_cost, t_cost, ft_cost),
    ~ ifelse(.x < 0.01, sprintf("%.3f", .x), sprintf("%.2f", .x))
  )) |>
  select(
    `Model name` = model_name, vRAM = vram, `I cost` = i_cost,
    `T cost` = t_cost, `FT cost` = ft_cost
  ) |>
  xtable::xtable(type = "latex") |>
  toLatex(
    include.rownames = FALSE,
    NA.string = "-",
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(output_tex,
  file = file.path("outputs", "tables", "tab_13_RQ3_aws_cost.tex")
)

# *--------------------------- ChatGPT API cost -------------------------------*
# Appendix Table 14: OpenAI cost estimates from logged token usage.
# token_usage.csv is copied from python/src/prompting/chatgpt/token_usage.csv
cgpt_cost_input_price <- 0.150 / 1e6
cgpt_cost_output_price <- 0.60 / 1e6
cgpt_runs_per_prompt <- 5

token_usage_df <- read_csv("token_usage.csv", show_col_types = FALSE)

cgpt_cost_df <- token_usage_df |>
  mutate(
    prompt = ifelse(english_variant, paste0(prompt, "_english"), prompt)
  ) |>
  group_by(prompt) |>
  summarise(
    prompt_tokens = sum(prompt_tokens) / cgpt_runs_per_prompt,
    completion_tokens = sum(completion_tokens) / cgpt_runs_per_prompt
  ) |>
  map_prompt_label() |>
  mutate(
    cost_usd = prompt_tokens * cgpt_cost_input_price +
      completion_tokens * cgpt_cost_output_price
  )

# Paper row order
cgpt_prompt_order <- c(
  "Zero-shot", "Few-shot (static)", "Few-shot (dynamic)",
  "Annotation (static)", "Annotation (dynamic)"
)

cgpt_cost_df <- cgpt_cost_df |>
  ungroup() |>
  mutate(
    english = str_detect(prompt, " ?\\[en\\]$"),
    prompt_base = str_remove(prompt, " ?\\[en\\]$")
  ) |>
  arrange(match(prompt_base, cgpt_prompt_order), english) |>
  select(-english, -prompt_base)

cgpt_cost_df <- cgpt_cost_df |>
  bind_rows(
    cgpt_cost_df |>
      ungroup() |>
      summarise(
        prompt = "Total",
        prompt_tokens = sum(prompt_tokens),
        completion_tokens = sum(completion_tokens),
        cost_usd = sum(cost_usd)
      )
  ) |>
  rename(
    Prompt = prompt, Input = prompt_tokens,
    Output = completion_tokens, Cost = cost_usd
  )

# Paper number format: space thousands separator, 2 dp on the Total row
format_tokens <- function(x, prompt) {
  ifelse(prompt == "Total",
    formatC(x, format = "f", digits = 2, big.mark = " "),
    formatC(x, format = "f", digits = 0, big.mark = " ")
  )
}

cgpt_cost_df <- cgpt_cost_df |>
  mutate(
    Input = format_tokens(Input, Prompt),
    Output = format_tokens(Output, Prompt),
    Cost = sprintf("%.2f", Cost)
  )

output_tex <- cgpt_cost_df |>
  xtable::xtable(type = "latex", align = c("l", "l", "r", "r", "r")) |>
  toLatex(
    include.rownames = FALSE,
    sanitize.text.function = identity,
    sanitize.colnames.function = function(x) xtable::sanitize(x)
  )

write(output_tex,
  file = file.path("outputs", "tables", "tab_14_RQ3_cgpt_cost.tex")
)

# *============================================================================*
