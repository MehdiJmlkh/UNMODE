CUDA_VISIBLE_DEVICES=0,1 python -m src.divpo.generate_pairs \
    --dataset infinite_chats_5k \
    --model google/gemma-3-4b-it \
    --n 100 \
    --rho 0.3 \
    --batch_size 32 \
    --temperature 1.0 \
