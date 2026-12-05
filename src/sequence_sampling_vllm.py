import json
import os

from .config import Methods
from .parser import load_config
from .utils import (
    current_datatime,
    set_seed,
)
from .generate_vllm import generate_sequence, generate_sequence_different_loras

VS_SYSTEM_PROMPT = """You are a helpful assistant.
For each query, generate exactly ten possible responses.
Each response must be enclosed in a <response>.
The output must contain exactly ten <response> blocks and nothing else.
Example format:

<response>
[response text]
</response>

<response>
[response text]
</response>

...

(repeat until there are exactly 10 <response> blocks)
"""


def main():
    set_seed(1)

    config = load_config()

    config.method = Methods.SEQUENCE

    base_dir = f"experiments/{current_datatime()}"
    response_dir = os.path.join(base_dir, "responses")
    config_dir = os.path.join(base_dir, "config")

    os.makedirs(response_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)

    print(json.dumps(config.to_dict(), indent=4))

    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=4)

    with open(f"{config.pretrained_path}/config/config.json", "r") as f:
        pretrained_config = json.load(f)
        pretrained_method = pretrained_config["method"]

    if pretrained_method == Methods.UNILOGIT_DATASET:
        generate_sequence(
            experiment_dir=config.pretrained_path,
            round_idx=config.unlearned_round,
            model_name=config.model_name,
            dataset_name=config.dataset,
            lora_rank=config.lora_rank,
            n_samples=config.n_samples,
            temperature=config.temperature_base,
            max_new_tokens=config.max_new_tokens,
            save_path=base_dir,
            seed=config.seed,
            gpu_memory_utilization=config.gpu_memory_utilization,
            system_prompt=VS_SYSTEM_PROMPT,
        )
    elif pretrained_method == Methods.UNILOGIT_SAMPLE:
        generate_sequence_different_loras(
            experiment_dir=config.pretrained_path,
            round_idx=config.unlearned_round,
            model_name=config.model_name,
            dataset_name=config.dataset,
            lora_rank=config.lora_rank,
            n_samples=config.n_samples,
            temperature=config.temperature_base,
            max_new_tokens=config.max_new_tokens,
            save_path=base_dir,
            seed=config.seed,
            gpu_memory_utilization=config.gpu_memory_utilization,
            system_prompt=VS_SYSTEM_PROMPT,
        )
    else:
        raise ValueError(f"Unknown pretrained method: {pretrained_method}")

    print("All experiments completed.")


if __name__ == "__main__":
    main()
