DATASET="$1"
MODEL_NAME="$2"


USE_OVERRIDE=true CUDA_VISIBLE_DEVICES=0,1 python3 -m src.OverRIDE.main \
    --model_name "$MODEL_NAME" \
    --dataset "$DATASET" \
    --n_samples 10 \
    --lr 1e-3 \
    --seed 0
