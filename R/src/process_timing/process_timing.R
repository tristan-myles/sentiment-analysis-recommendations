# *============================================================================*
library(readr)
library(dplyr)
library(orderly)

orderly_artefact(
  description = "Timing outputs",
  c("timings.csv", "fine_tuned_times.csv")
)

# *-------------------------------- load data ---------------------------------*
cgpt_timing_df <- read_csv("data/cgpt_clean_times.csv",
  show_col_types = FALSE
)
cgpt_timing_df$model_class <- "chatgpt"
cgpt_timing_df$fold <- NA

hf_timing_df <- read_csv("data/hf_clean_times.csv",
  show_col_types = FALSE
)

hf_timing_df <- hf_timing_df |>
  mutate(model_id = ifelse(adapter_path != "None",
    paste0(model_id, "_fine-tuned"),
    model_id
  ))

encoder_timing_df <- read_csv("data/encoder_times.csv",
  show_col_types = FALSE
)
encoder_timing_df$prompt <- "None"
encoder_timing_df$run_number <- NA
encoder_timing_df$fold <- NA
encoder_timing_df$english_variant <- NA
encoder_timing_df$model_class <- "encoder"
encoder_timing_df$model_id <- encoder_timing_df$output_prefix

lexicon_timing_df <- read_csv("data/lexicon_time.csv",
  show_col_types = FALSE
)
lexicon_timing_df$prompt <- "None"
lexicon_timing_df$run_number <- NA
lexicon_timing_df$fold <- NA
lexicon_timing_df$english_variant <- NA
lexicon_timing_df$model_class <- "lexicon"
lexicon_timing_df$model_id <- "VADER"

cgpt_timing_reduced_df <- cgpt_timing_df |>
  select(
    model_id, model_class, prompt, english_variant, run_number, fold,
    wall_time_seconds, cpu_time_seconds
  )
hf_timing_reduced_df <- hf_timing_df |>
  select(
    model_id, model_class, prompt, english_variant, run_number, fold,
    wall_time_seconds, cpu_time_seconds
  )
encoder_timing_reduced_df <- encoder_timing_df |>
  select(
    model_id, model_class, prompt, english_variant, run_number, fold,
    wall_time_seconds, cpu_time_seconds
  )
lexicon_timing_reduced_df <- lexicon_timing_df |>
  select(
    model_id, model_class, prompt, english_variant, run_number, fold,
    wall_time_seconds, cpu_time_seconds
  )

timing_df <- cgpt_timing_reduced_df |>
  rbind(
    hf_timing_reduced_df,
    encoder_timing_reduced_df,
    lexicon_timing_reduced_df
  )

timing_df |>
  write_csv("timings.csv")

# *----------------------------- Fine-tuning times -----------------------------*
# Wandb trial exports: one "finished" run plus the crashed hyperparameter
# sweep trials (encoder models), or all "crashed" 5-fold runs (Llama/Mistral).
# Runtime (seconds) is summed across every row per file, i.e. total compute
# time spent fine-tuning each model, including failed/sweep trials.
fine_tuning_files <- c(
  bernice_timer = "data/fine_tuning_data/bernice_trial_times.csv",
  xlm_roberta_base_sentiment_fine_tuned_timer = "data/fine_tuning_data/XLM_base_trial_times.csv",
  xlm_roberta_large_timer = "data/fine_tuning_data/XLM_large_2022_trial_times.csv",
  `Meta-Llama-3-8B-Instruct_fine-tuned` = "data/fine_tuning_data/Llama_3.csv",
  `Mistral-7B-Instruct-v0.3_fine-tuned` = "data/fine_tuning_data/Mistral.csv"
)

fine_tuning_model_class <- c(
  bernice_timer = "encoder",
  xlm_roberta_base_sentiment_fine_tuned_timer = "encoder",
  xlm_roberta_large_timer = "encoder",
  `Meta-Llama-3-8B-Instruct_fine-tuned` = "llm",
  `Mistral-7B-Instruct-v0.3_fine-tuned` = "llm"
)

fine_tuned_times_df <- lapply(names(fine_tuning_files), function(model_id) {
  runtime_df <- read_csv(fine_tuning_files[[model_id]], show_col_types = FALSE)
  data.frame(
    model_id = model_id,
    model_class = fine_tuning_model_class[[model_id]],
    wall_time_seconds = sum(runtime_df$Runtime)
  )
}) |>
  bind_rows()

fine_tuned_times_df |>
  write_csv("fine_tuned_times.csv")
# *============================================================================*
