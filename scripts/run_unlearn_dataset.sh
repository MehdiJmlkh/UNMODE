#!/bin/bash

CUDA_DEVICE="$1"
DATASET="$2"


CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -m src.unlearn_dataset \
    --dataset "$DATASET" \
    --model_name Qwen/Qwen3-8B \
    --n_samples 1 \
    --generation_batch 16 \
    --temperature_base 1.0 \
    --rounds 10 \
    --epochs 2 \
    --batch_size 1 \
    --lr 5e-7 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --online_round 1 \
    # --unlearn_method npo \
    # --beta 1.0