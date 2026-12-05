CUDA_VISIBLE_DEVICES=0,1 python3 evaluate.py \
    $(find experiments -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -r | head -n 12)
