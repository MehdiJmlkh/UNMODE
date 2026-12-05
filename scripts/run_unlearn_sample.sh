#!/bin/bash

CUDA_DEVICE="$1"
DATASET="$2"
MODEL_NAME="$3"
ONLINE="$4"


CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python -m src.unlearn_sample \
    --dataset "$DATASET" \
    --model_name "$MODEL_NAME" \
    --n_samples 1 \
    --generation_batch 32 \
    --temperature_base 1.0 \
    --rounds 10 \
    --epochs 2 \
    --batch_size 1 \
    --lr 5e-5 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --online_round "$ONLINE" \
    --seed 0