#!/bin/bash

CSV="experiments.csv"

# Read the header into an array
IFS=',' read -r -a headers < "$CSV"

# Read each remaining row
tail -n +2 "$CSV" | while IFS=',' read -r -a values
do
    args=()
    method=""
    env_vars=()

    for i in "${!headers[@]}"; do
        header=$(echo "${headers[$i]}" | xargs)
        value=$(echo "${values[$i]}" | xargs)

        # Extract method but don't add it to args
        if [[ "$header" == "method" ]]; then
            method="$value"
            continue
        fi

        # Skip empty values
        if [[ -n "$value" ]]; then
            args+=("--$header" "$value")
        fi
    done

    if [[ -z "$method" ]]; then
        echo "Error: method is missing"
        continue
    fi

    # Enable Override only for OverRIDE.main
    if [[ "$method" == "OverRIDE.main" ]]; then
        env_vars+=("USE_OVERRIDE=true")
    fi

    echo "Running: ${env_vars[*]} CUDA_VISIBLE_DEVICES=0,1 python -m src.$method ${args[*]}"
    env "${env_vars[@]}" CUDA_VISIBLE_DEVICES=0,1 python -m "src.$method" "${args[@]}"
done

./scripts/run_novelty_eval.sh