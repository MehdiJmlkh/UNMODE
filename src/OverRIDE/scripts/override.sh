#!/bin/bash
clear
set -x

MODEL="Qwen/Qwen3-8B"
TASK="ccnews"
CONFIG="default"

SAMPLE_NUM=10
TOPP=0.9
TOPK=20
MINP=0.05
LAMBDA=0.8
LR=1e-3

USE_OVERRIDE=true CUDA_VISIBLE_DEVICES=0,1 python main.py \
    --config-path=config \
    --config-name="$CONFIG" \
    main.method=override \
    engine.model="$MODEL" \
    dataset.task="$TASK" \
    engine.n="$SAMPLE_NUM" \
    engine.top_p="$TOPP" \
    engine.temperature=1.0 \
    engine.override.lambd="$LAMBDA" \
    engine.override.learning_rate="$LR" \
    evaluator.output_dir="./results/override"