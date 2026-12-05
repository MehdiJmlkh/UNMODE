import gc
import json
import os
import secrets
import torch

from .parser import load_config
from .model import (
    load_train_model,
    load_reference_model,
    load_tokenizer,
)

from .generate import generate_samples_dataset

from .dataset.dataset import ForgetDataset, RetainDataset

from .train import train_unlearning_dataset

from .utils import (
    save_responses,
    cleanup_cuda_memory,
    current_datatime,
    set_seed,
    load_dataset,
)

from .config import Methods, UnlearnMethods


def main():
    set_seed(1)
    config = load_config()
    config.method = Methods.UNILOGIT_DATASET

    base_dir = f"experiments/{current_datatime()}_{secrets.randbelow(1000):03d}"
    response_dir = os.path.join(base_dir, "responses")
    adapter_dir = os.path.join(base_dir, "adapters")
    config_dir = os.path.join(base_dir, "config")

    os.makedirs(response_dir, exist_ok=True)
    os.makedirs(adapter_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)

    print(json.dumps(config.to_dict(), indent=4))

    with open(os.path.join(config_dir, "config.json"), "w") as f:

        json.dump(
            config.to_dict(),
            f,
            indent=4,
        )

    print("Loading tokenizer...")

    tokenizer = load_tokenizer(config.model_name)

    print("Loading retain dataset...")

    retain_dataset = RetainDataset(
        tokenizer=tokenizer,
        max_samples=2000,
        max_length=256,
    )

    print(f"Loading {config.dataset} dataset...")

    dataset = load_dataset(config.dataset)

    prompts = list(dataset)

    print(f"Number of prompts: {len(prompts)}")

    cleanup_cuda_memory()

    print("Loading trainable model...")

    model = load_train_model(
        model_name=config.model_name,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_targets=config.lora_targets,
    )

    print("=" * 80)

    print("Generating initial responses " "for all prompts...")

    print("=" * 80)

    if config.pretrained_path is not None:
        responses_dir = os.path.join("experiments", config.pretrained_path, "responses")

        responses_per_prompt = []

        for query_id in range(len(prompts)):
            response_file = os.path.join(
                responses_dir,
                f"query_{query_id:03d}_step_{0:06d}.json",
            )

            if not os.path.exists(response_file):
                raise FileNotFoundError(f"Missing response file: {response_file}")

            with open(response_file, "r") as f:
                responses = json.load(f)

            responses_per_prompt.append(responses)

    else:
        responses_per_prompt = generate_samples_dataset(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            n_samples=config.n_samples,
            batch_size=config.generation_batch,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature_base,
            top_p=0.95,
            dataset_name=config.dataset,
        )

    all_prompts = []
    all_responses = []

    for query_id, responses in enumerate(responses_per_prompt):
        save_responses(
            responses=responses,
            query_id=query_id,
            global_step=0,
            response_dir=response_dir,
        )

        selected_responses = responses[
            config.unlearn_start_index : config.unlearn_end_index
        ]

        all_prompts.extend([prompts[query_id]] * len(selected_responses))

        all_responses.extend(selected_responses)

    print("=" * 80)

    print(f"Initial forget dataset size: " f"{len(all_responses)}")

    print("=" * 80)

    forget_dataset = ForgetDataset(
        prompts=all_prompts,
        answers=all_responses,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )

    print("Loading reference model...")

    if config.unlearn_method == UnlearnMethods.NPO:
        reference_model = load_reference_model(config.model_name)
        reference_model.eval()
    elif config.unlearn_method == UnlearnMethods.UNILOGIT:
        reference_model = None
    else:
        raise ValueError(f"Unknown unlearn method: {config.unlearn_method}")

    print("=" * 80)

    print("Starting global unlearning...")

    print("=" * 80)

    train_unlearning_dataset(
        model=model,
        reference_model=reference_model,
        forget_dataset=forget_dataset,
        retain_dataset=retain_dataset,
        tokenizer=tokenizer,
        prompts=prompts,
        rounds=config.rounds,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        lambda_forget=config.lambda_forget,
        lambda_retain=config.lambda_retain,
        lambda_kl_forget=config.lambda_kl_forget,
        lambda_kl_retain=config.lambda_kl_retain,
        lambda_entropy=config.lambda_entropy,
        beta=config.beta,
        device="cuda",
        max_length=config.max_length,
        max_new_tokens=config.max_new_tokens,
        n_samples=config.n_samples,
        generation_batch=config.generation_batch,
        temperature=config.temperature_base,
        response_dir=response_dir,
        adapter_dir=adapter_dir,
        online_round=config.online_round,
        unlearn_start_index=config.unlearn_start_index,
        unlearn_end_index=config.unlearn_end_index,
        dataset_name=config.dataset,
        unlearn_method=config.unlearn_method
    )

    del model
    del reference_model
    del tokenizer

    gc.collect()

    torch.cuda.empty_cache()

    print("All experiments completed.")


if __name__ == "__main__":

    main()
