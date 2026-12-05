from datasets import load_dataset
from transformers import AutoTokenizer
from trl import DPOConfig, DPOTrainer
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
import os
import json
from ..utils import current_datatime
from ..parser import load_config
from ..model import get_lora_config


def main():
    config = load_config()
    config.method = "divpo"

    dataset_name = f"src/divpo/pairs/{config.dataset}.jsonl"

    base_dir = f"experiments/{current_datatime()}"
    config_dir = os.path.join(base_dir, "config")
    output_dir = os.path.join(base_dir, "checkpoints")

    os.makedirs(config_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    print(json.dumps(config.to_dict(), indent=4))

    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=4)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    dataset = load_dataset(
        "json",
        data_files=dataset_name,
        split="train",
    )

    # Keep only what DPOTrainer needs.
    dataset = dataset.select_columns(
        [
            "prompt",
            "chosen",
            "rejected",
        ]
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    model.config.use_cache = False

    peft_config = get_lora_config(
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        targets=config.lora_targets,
    )

    training_args = DPOConfig(
        output_dir=output_dir,
        beta=0.1,
        learning_rate=config.lr,
        max_steps=config.steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=None,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        weight_decay=0.0,
        max_length=2048,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
