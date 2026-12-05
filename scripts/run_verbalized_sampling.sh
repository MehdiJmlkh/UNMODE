CUDA_VISIBLE_DEVICES=0,1 python -m src.verbalized_sampling_vllm \
    --dataset infinite_chats \
    --model_name Qwen/Qwen3-8B \
    --n_samples 10 \
    --temperature_base 1.0 \
    --rounds 0 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --gpu_memory_utilization 0.7 \
    --seed 0 2>&1 | tee verbalized_sampling.log

