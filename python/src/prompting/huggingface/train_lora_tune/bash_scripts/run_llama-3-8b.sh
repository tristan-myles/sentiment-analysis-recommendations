#!/usr/bin/env bash
# LoRA fine-tune Llama 3 8B: zero_shot, native instructions, 5 trials per fold (as run)
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/python"

MODEL=meta-llama/Meta-Llama-3-8B-Instruct

# published run: -ng 3 -nc 64
python -m src.prompting.huggingface.train_lora_tune \
  -m "$MODEL" -mc llama -p zero_shot \
  -ng 1 -nc 4 -nt 5 -t /tmp/llm_lora_ray
