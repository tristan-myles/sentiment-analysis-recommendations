#!/usr/bin/env bash
# LoRA fine-tune Mistral 7B: zero_shot, native instructions, 5 trials per fold (as run)
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

MODEL=mistralai/Mistral-7B-Instruct-v0.3

# published run: -ng 3 -nc 64
python -m src.prompting.huggingface.train_lora_tune \
  -m "$MODEL" -mc mistral -p zero_shot \
  -ng 1 -nc 4 -nt 5 -t /tmp/llm_lora_ray
