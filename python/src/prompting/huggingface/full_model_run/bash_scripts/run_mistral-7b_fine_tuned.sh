#!/usr/bin/env bash
# Fine-tuned Mistral 7B: every prompt, native + English instructions, all 5 val folds
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

MODEL=mistralai/Mistral-7B-Instruct-v0.3
# adapters from the zero_shot LoRA run, used for every prompt
WEIGHTS=src/prompting/huggingface/model_weights/Mistral-7B-Instruct-v0.3_zero_shot
BEST=src/prompting/huggingface/full_model_run/combined_mistral_best.csv

CHECKPOINTS=(
  "get_objective_02be7918_1_learning_rate=0.0000,lora_alpha=8,lora_dropout=0.0000,lora_r=16,num_train_epochs=10,per_device_train_batc_2025-04-30_15-24-46"
  "get_objective_f56692f2_5_learning_rate=0.0000,lora_alpha=128,lora_dropout=0.0500,lora_r=64,num_train_epochs=9,per_device_train_bat_2025-05-01_06-28-39"
  "get_objective_737344c0_5_learning_rate=0.0000,lora_alpha=256,lora_dropout=0.0500,lora_r=128,num_train_epochs=12,per_device_train_b_2025-05-01_18-01-42"
  "get_objective_d9c4afe8_3_learning_rate=0.0000,lora_alpha=32,lora_dropout=0.0500,lora_r=32,num_train_epochs=13,per_device_train_bat_2025-05-02_00-26-17"
  "get_objective_f8ebdb34_5_learning_rate=0.0000,lora_alpha=256,lora_dropout=0.1000,lora_r=8,num_train_epochs=6,per_device_train_batc_2025-05-02_14-39-13"
)

for ev in "" -ev; do
  for prompt in zero_shot few_shot few_shot_static annotation annotation_few_shot; do
    for fold in {0..4}; do
      python -m src.prompting.huggingface.full_model_run \
        -i "src/data/outputs/val/val_fold_${fold}.xlsx" \
        -m "$MODEL" -mc mistral -p "$prompt" $ev \
        -ap "$WEIGHTS/Mistral-7B-Instruct-v0.3_fine-tuned_fold_${fold}/${CHECKPOINTS[$fold]}/checkpoint_000000" \
        -br "$BEST" -f "$fold"
    done
  done
done
