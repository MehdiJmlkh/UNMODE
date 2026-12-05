import hydra
import os
from omegaconf import DictConfig, OmegaConf
from ..utils import load_dataset, current_datatime, save_responses
from ..parser import load_config
from ..generate_vllm import prepare_prompts, make_chat_prompts

from transformers import AutoTokenizer

import vllm.model_executor.layers.logits_processor as logits_processor_module
from .modeling import OverRIDELogitsProcessor

logits_processor_module.LogitsProcessor = OverRIDELogitsProcessor
import vllm.v1.worker.gpu_model_runner as gpu_model_runner_module
from .gpu_model_runner import GPUModelRunnerForOverRIDE

gpu_model_runner_module.GPUModelRunner = GPUModelRunnerForOverRIDE

from .engine import Engine
import json


# @hydra.main(config_path="config", config_name="default", version_base=None)
def main():
    config = load_config()
    config.method = "override"

    base_dir = f"experiments/{current_datatime()}"
    config_dir = os.path.join(base_dir, "config")
    responses_dir = os.path.join(base_dir, "responses")

    os.makedirs(config_dir, exist_ok=True)
    os.makedirs(responses_dir, exist_ok=True)

    print(json.dumps(config.to_dict(), indent=4))

    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=4)

    print("Initializing engine...")
    engine = Engine(config)

    # Format prompts
    print("Formatting prompts...")

    dataset = load_dataset(config.dataset)
    prompts = list(dataset)

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=True,
    )

    contents = prepare_prompts(prompts, config.dataset)
    batch_texts = make_chat_prompts(tokenizer, contents)

    print("Generating responses...")
    all_responses = engine.generate_responses_override(batch_texts)

    for query_id, responses in enumerate(all_responses):
        save_responses(
            responses=responses,
            query_id=query_id,
            global_step=0,
            response_dir=responses_dir,
        )


if __name__ == "__main__":
    main()
