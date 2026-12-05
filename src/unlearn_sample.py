import gc
import json
import os
import torch
import secrets

from .parser import load_config
from .model import load_train_model, load_reference_model, load_tokenizer
from .generate import generate_samples
from .dataset.dataset import ForgetDataset, RetainDataset
from .train import train_unlearning_sample
from .utils import (
    save_responses,
    cleanup_cuda_memory,
    current_datatime,
    set_seed,
    load_dataset,
)


def main():
    set_seed(1)

    config = load_config()

    base_dir = f"experiments/{current_datatime()}_{secrets.randbelow(1000):03d}"
    response_dir = os.path.join(base_dir, "responses")
    adapter_dir = os.path.join(base_dir, "adapters")
    config_dir = os.path.join(base_dir, "config")

    os.makedirs(response_dir, exist_ok=True)
    os.makedirs(adapter_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)

    print(json.dumps(config.to_dict(), indent=4))

    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=4)

    # Load static resources once

    print("Loading tokenizer...")
    tokenizer = load_tokenizer(config.model_name)

    print("Loading reference model...")
    # reference_model = load_reference_model(config.model_name)
    # reference_model.eval()
    reference_model = None

    print("Loading retain dataset...")
    retain_dataset = RetainDataset(
        tokenizer=tokenizer,
        max_samples=2000,
        max_length=256,
    )

    dataset = load_dataset(config.dataset)

    for query_id, prompt in enumerate(dataset):

        print("=" * 80)
        print(f"Query {query_id+1}/{len(dataset)}")
        print("=" * 80)

        cleanup_cuda_memory()

        print("Loading trainable model...")
        model = load_train_model(
            model_name=config.model_name,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_targets=config.lora_targets,
        )

        print("Generating samples...")

        responses = generate_samples(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            n_samples=config.n_samples,
            batch_size=config.generation_batch,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature_base,
            top_p=0.95,
            dataset_name=config.dataset,
        )

        save_responses(
            responses=responses,
            query_id=query_id,
            global_step=0,
            response_dir=response_dir,
        )
        responses = responses[config.unlearn_start_index : config.unlearn_end_index]

        forget_dataset = ForgetDataset(
            prompts=[prompt] * len(responses),
            answers=responses,
            tokenizer=tokenizer,
            max_length=config.max_length,
        )

        print("Starting unlearning...")

        train_unlearning_sample(
            model=model,
            reference_model=reference_model,
            forget_dataset=forget_dataset,
            retain_dataset=retain_dataset,
            tokenizer=tokenizer,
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
            prompt=prompt,
            query_id=query_id,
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
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        print(f"Finished query {query_id + 1}")

    del reference_model
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    print("All experiments completed.")


if __name__ == "__main__":
    main()
