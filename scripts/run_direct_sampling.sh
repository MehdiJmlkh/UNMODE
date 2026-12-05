CUDA_VISIBLE_DEVICES=0,1 python -m src.direct_sampling_vllm \
    --dataset infinite_chats \
    --model_name Qwen/Qwen3-8B \
    --n_samples 10 \
    --temperature_base 1.0 \
    --rounds 10 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --gpu_memory_utilization 0.94 \
    --seed 0 2>&1 | tee direct_sampling.log

