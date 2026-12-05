EXPERIMENT_PATHS=(
    20261020_0408
)

for EXPERIMENT_PATH in "${EXPERIMENT_PATHS[@]}"; do
    echo "Running experiment: $EXPERIMENT_PATH"

    python -m src.humaneval.create_samples \
        --experiment_path "$EXPERIMENT_PATH"

    python -m src.humaneval.evaluate \
        --experiment_path "$EXPERIMENT_PATH"
done