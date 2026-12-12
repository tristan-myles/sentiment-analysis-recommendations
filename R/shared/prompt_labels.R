library(dplyr)
library(stringr)

map_prompt_label <- function(df) {
  df |>
    mutate(
      prompt = case_when(
        prompt == "zero_shot" ~ "Zero-shot",
        prompt == "zero_shot_english" ~ "Zero-shot [en]",
        prompt == "few_shot_static" ~ "Few-shot (static)",
        prompt == "few_shot_static_english" ~ "Few-shot (static)[en]",
        prompt == "few_shot" ~ "Few-shot (dynamic)",
        prompt == "few_shot_english" ~ "Few-shot (dynamic)[en]",
        prompt == "annotation" ~ "Annotation (static)",
        prompt == "annotation_english" ~ "Annotation (static)[en]",
        prompt == "annotation_few_shot" ~ "Annotation (dynamic)",
        prompt == "annotation_few_shot_english" ~ "Annotation (dynamic)[en]",
        prompt == "none" ~ "-"
      )
    )
}

format_model_name <- function(df) {
  df |>
    group_by(model_name, prompt) |>
    mutate(model_name = case_when(
      model_name == "gpt-4o-mini-2024-07-18" ~ "GPT-4o mini",
      model_name == "bernice" ~ "Bernice [fine-tuned]",
      model_name == "bernice_timer" ~ "Bernice [fine-tuned]",
      model_name == "xlm-roberta-base-hp" ~ "Twitter XLM-RoBERTa (base-sentiment)[fine-tuned]",
      model_name == "xlm_roberta_base_sentiment_fine_tuned_timer" ~ "Twitter XLM-RoBERTa (base-sentiment)[fine-tuned]",
      model_name == "xlm_roberta_large_2022" ~ "Twitter XLM-RoBERTa (large)[fine-tuned]",
      model_name == "xlm_roberta_large_timer" ~ "Twitter XLM-RoBERTa (large)[fine-tuned]",
      model_name == "twitter_xlm_roberta_base_sentiment" ~ "Twitter XLM-RoBERTa (base-sentiment)",
      model_name == "xlm_roberta_base_sentiment_timer" ~ "Twitter XLM-RoBERTa (base-sentiment)",
      model_name == "Meta-Llama-3-8B-Instruct" ~ "Llama 3 8B",
      model_name == "meta-llama/Meta-Llama-3-8B-Instruct" ~ "Llama 3 8B",
      model_name == "Llama-3.1-8B-Instruct" ~ "Llama 3.1 8B",
      model_name == "meta-llama/Llama-3.1-8B-Instruct" ~ "Llama 3.1 8B",
      model_name == "Mistral-7B-Instruct-v0.3" ~ "Mistral v0.3 7B",
      model_name == "mistralai/Mistral-7B-Instruct-v0.3" ~ "Mistral v0.3 7B",
      model_name == "Meta-Llama-3-8B-Instruct_fine-tuned" ~ "Llama 3 8B [fine-tuned]",
      model_name == "meta-llama/Meta-Llama-3-8B-Instruct_fine-tuned" ~ "Llama 3 8B [fine-tuned]",
      model_name == "Mistral-7B-Instruct-v0.3_fine-tuned" ~ "Mistral v0.3 7B [fine-tuned]",
      model_name == "mistralai/Mistral-7B-Instruct-v0.3_fine-tuned" ~ "Mistral v0.3 7B [fine-tuned]",
      model_name == "VADER" ~ "VADER"
    ))
}

format_promt_model_name <- function(df, format_model_name) {
  df |>
    map_prompt_label() |>
    format_model_name()
}

format_latex_model_name <- function(df) {
  df |>
    mutate(
      model_name = str_replace(
        model_name, "Twitter XLM-RoBERTa \\(large\\)", fixed("XLM-T$_{LARGE}$")
      ),
      model_name = str_replace(
        model_name, "Twitter XLM-RoBERTa \\(base-sentiment\\)", fixed("XLM-T$_{SENT}$")
      ),
      model_name = str_replace(
        model_name, " ?\\[fine-tuned\\]", fixed("$^{FT}$")
      )
    )
}
