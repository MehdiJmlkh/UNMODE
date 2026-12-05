CUDA_VISIBLE_DEVICES=1 python -m src.divpo.train_divpo \
    --dataset infinite_chats_5k_google-gemma-3-12b-it_rho_0.3_temp_1.0 \
    --model google/gemma-3-12b-it \
    --lr 1e-6 \
    --gpu_memory_utilization 0.92