import json
import os

from .parser import load_config
from .utils import current_datatime, set_seed
from .generate_vllm import generate_vllm, generate_vllm_different_loras
from .config import Methods


def main():
    set_seed(1)

    config = load_config()
    config.method = "direct"

    base_dir = f"experiments/{current_datatime()}"
    config_dir = os.path.join(base_dir, "config")

    os.makedirs(config_dir, exist_ok=True)

    print(json.dumps(config.to_dict(), indent=4))

    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=4)

    if config.pretrained_path:
        with open(f"{config.pretrained_path}/config/config.json", "r") as f:
            pretrained_config = json.load(f)
            pretrained_method = pretrained_config["method"]
    else:
        pretrained_method = None

    if pretrained_method == Methods.UNILOGIT_SAMPLE:
        start_round = 1
    else:
        start_round = 0

    end_round = config.rounds

    if config.unlearned_round is not None:
        start_round = config.unlearned_round
        end_round = start_round + 1

    for round_idx in range(start_round, end_round):
        if pretrained_method == Methods.UNILOGIT_SAMPLE:
            generate_vllm_different_loras(
                experiment_dir=config.pretrained_path,
                round_idx=round_idx,
                model_name=config.model_name,
                dataset_name=config.dataset,
                lora_rank=config.lora_rank,
                n_samples=config.n_samples,
                temperature=config.temperature_base,
                max_new_tokens=config.max_new_tokens,
                save_path=base_dir,
                seed=config.seed,
                gpu_memory_utilization=config.gpu_memory_utilization,
            )
        else:
            generate_vllm(
                experiment_dir=config.pretrained_path,
                round_idx=round_idx,
                model_name=config.model_name,
                dataset_name=config.dataset,
                lora_rank=config.lora_rank,
                n_samples=config.n_samples,
                temperature=config.temperature_base,
                max_new_tokens=config.max_new_tokens,
                save_path=base_dir,
                seed=config.seed,
                gpu_memory_utilization=config.gpu_memory_utilization,
                trainer_checkpoint=(pretrained_method == Methods.DIVPO),
            )

        if pretrained_method == Methods.DIVPO:
            break

        print("=" * 100)
        print(f"Generation completed: round {round_idx}")
        print("=" * 100)


if __name__ == "__main__":
    main()
