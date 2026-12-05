#!/usr/bin/env bash
# Fine-tuned Llama 3 8B: every prompt, native + English instructions, all 5 val folds
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

MODEL=meta-llama/Meta-Llama-3-8B-Instruct
# adapters from the zero_shot LoRA run, used for every prompt
WEIGHTS=src/prompting/huggingface/model_weights/Meta-Llama-3-8B-Instruct_zero_shot
BEST=src/prompting/huggingface/full_model_run/combined_llama_best.csv

# best trial per fold (as run)
CHECKPOINTS=(
  "get_objective_937f19b6_4_learning_rate=0.0000,lora_alpha=256,lora_dropout=0.0000,lora_r=32,num_train_epochs=8,per_device_train_bat_2025-04-28_14-03-58"
  "get_objective_b113ed9a_4_learning_rate=0.0000,lora_alpha=32,lora_dropout=0.0000,lora_r=256,num_train_epochs=8,per_device_train_bat_2025-04-28_22-26-09"
  "get_objective_f2835ca2_2_learning_rate=0.0000,lora_alpha=256,lora_dropout=0.1000,lora_r=128,num_train_epochs=6,per_device_train_ba_2025-04-29_03-52-01"
  "get_objective_d0770489_3_learning_rate=0.0000,lora_alpha=256,lora_dropout=0.0000,lora_r=128,num_train_epochs=9,per_device_train_ba_2025-04-29_14-18-11"
  "get_objective_f63fb606_2_learning_rate=0.0000,lora_alpha=16,lora_dropout=0.1000,lora_r=64,num_train_epochs=9,per_device_train_batc_2025-04-29_22-26-31"
)

for ev in "" -ev; do
  for prompt in zero_shot few_shot few_shot_static annotation annotation_few_shot; do
    for fold in {0..4}; do
      python -m src.prompting.huggingface.full_model_run \
        -i "src/data/outputs/val/val_fold_${fold}.xlsx" \
        -m "$MODEL" -mc llama -p "$prompt" $ev \
        -ap "$WEIGHTS/Meta-Llama-3-8B-Instruct_fine-tuned_fold_${fold}/${CHECKPOINTS[$fold]}/checkpoint_000000" \
        -br "$BEST" -f "$fold"
    done
  done
done
