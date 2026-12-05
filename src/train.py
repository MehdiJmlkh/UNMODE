import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import os
from .generate import generate_samples
from .loss.unilogit import UniLogitLoss
from .loss.npo import NPOUnlearningLoss
from .config import UnlearnMethods 
from .dataset.dataset import ForgetDataset
from .utils import save_responses, cleanup_cuda_memory
from .generate import generate_samples_dataset
from pathlib import Path
from peft import PeftModel


def train_unlearning_sample(
    model,
    reference_model,
    forget_dataset,
    retain_dataset,
    tokenizer,
    rounds=10,
    epochs=2,
    batch_size=1,
    lr=5e-5,
    lambda_forget=1.0,
    lambda_retain=0.0,
    lambda_kl_forget=0.0,
    lambda_kl_retain=0.0,
    lambda_entropy=0.0,
    beta=0.0,
    device="cuda",
    prompt=None,
    query_id=0,
    max_length=512,
    max_new_tokens=256,
    n_samples=10,
    generation_batch=4,
    temperature=1.0,
    adapter_dir="outputs/adapters",
    response_dir="outputs/responses",
    online_round=1,
    unlearn_start_index=0,
    unlearn_end_index=1,
    dataset_name="",
    unlearn_method=UnlearnMethods.UNILOGIT,
):
    forget_loader = DataLoader(
        forget_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    retain_loader = DataLoader(
        retain_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )

    if unlearn_method == UnlearnMethods.UNILOGIT:
        loss_fn = UniLogitLoss(
            lambda_forget=lambda_forget,
            lambda_retain=lambda_retain,
            lambda_kl_forget=lambda_kl_forget,
            lambda_kl_retain=lambda_kl_retain,
            lambda_entropy=lambda_entropy,
            beta=beta,
        )
    elif unlearn_method == UnlearnMethods.NPO:
        loss_fn = NPOUnlearningLoss(
            lambda_forget=lambda_forget,
            lambda_retain=lambda_retain,
            lambda_kl_forget=lambda_kl_forget,
            lambda_kl_retain=lambda_kl_retain,
            lambda_entropy=lambda_entropy,
            beta=beta,
        )
    else:
        raise ValueError(f"Unknown unlearn method: {unlearn_method}")

    if reference_model:
        reference_model.eval()

    model.train()

    scaler = torch.amp.GradScaler("cuda")

    # os.makedirs(adapter_dir, exist_ok=True)
    os.makedirs(response_dir, exist_ok=True)

    global_step = 0

    for round in range(1, rounds):
        for epoch in range(epochs):
            cleanup_cuda_memory()

            print(f"\nRound {round+1}/{rounds} - Epoch {epoch+1}/{epochs}")

            total_loss = 0

            retain_iter = iter(retain_loader)

            progress = tqdm(forget_loader)

            for forget_batch in progress:

                forget_batch = {k: v.to(device) for k, v in forget_batch.items()}

                try:
                    retain_batch = next(retain_iter)

                except StopIteration:

                    retain_iter = iter(retain_loader)

                    retain_batch = next(retain_iter)

                retain_batch = {k: v.to(device) for k, v in retain_batch.items()}

                optimizer.zero_grad()

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn(
                        model,
                        reference_model,
                        forget_batch,
                        retain_batch,
                    )

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                scaler.step(optimizer)

                scaler.update()

                total_loss += loss.item()

                progress.set_description(f"loss={loss.item():.4f}")

                global_step += 1

        # Save LoRA adapter
        adapter_path = os.path.join(
            adapter_dir,
            f"query_{query_id:03d}_round_{round:03d}.json",
        )

        save_adapter(model, adapter_path)

        responses = generate_samples(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            n_samples=n_samples,
            batch_size=generation_batch,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            dataset_name=dataset_name,
        )

        save_responses(responses, query_id, round, response_dir)
        responses = responses[unlearn_start_index:unlearn_end_index]

        print("avg loss:", total_loss / len(forget_loader))

        if online_round != 0 and round % online_round == 0:
            forget_prompts = [prompt for _ in responses]

            forget_dataset = ForgetDataset(
                prompts=forget_prompts,
                answers=responses,
                tokenizer=tokenizer,
                max_length=max_length,
            )

            forget_loader = DataLoader(
                forget_dataset,
                batch_size=batch_size,
                shuffle=True,
            )

    return model


def save_adapter(model, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(save_dir)


def load_adapter(model, adapter_path):
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"Adapter checkpoint not found: {adapter_path}")

    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        is_trainable=True,
    )

    print(f"Loaded adapter from: {adapter_path}")

    return model


def load_lora(base_model, lora_dir):
    """
    Load a saved LoRA adapter onto an already-loaded base model.

    Args:
        base_model: The already-loaded HuggingFace base model.
        lora_dir: Directory containing the saved LoRA adapter.

    Returns:
        PeftModel with the LoRA adapter attached.
    """
    model = PeftModel.from_pretrained(
        base_model,
        lora_dir,
    )

    return model


def train_unlearning_dataset(
    model,
    reference_model,
    forget_dataset,
    retain_dataset,
    tokenizer,
    prompts,
    rounds=3,
    epochs=1,
    batch_size=1,
    lr=5e-5,
    lambda_forget=1.0,
    lambda_retain=0.5,
    lambda_kl_forget=1.0,
    lambda_kl_retain=0.1,
    lambda_entropy=0.0,
    beta=0.5,
    device="cuda",
    max_length=512,
    max_new_tokens=256,
    n_samples=10,
    generation_batch=4,
    temperature=1.0,
    adapter_dir="outputs/adapters",
    response_dir="outputs/responses",
    online_round=1,
    unlearn_start_index=0,
    unlearn_end_index=1,
    dataset_name="",
    unlearn_method=UnlearnMethods.UNILOGIT,
):
    forget_loader = DataLoader(
        forget_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    retain_loader = DataLoader(
        retain_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    optimizer = AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters(),
        ),
        lr=lr,
    )
    
    if unlearn_method == UnlearnMethods.UNILOGIT:
        loss_fn = UniLogitLoss(
            lambda_forget=lambda_forget,
            lambda_retain=lambda_retain,
            lambda_kl_forget=lambda_kl_forget,
            lambda_kl_retain=lambda_kl_retain,
            lambda_entropy=lambda_entropy,
            beta=beta,
        )
    elif unlearn_method == UnlearnMethods.NPO:
        loss_fn = NPOUnlearningLoss(
            lambda_forget=lambda_forget,
            lambda_retain=lambda_retain,
            lambda_kl_forget=lambda_kl_forget,
            lambda_kl_retain=lambda_kl_retain,
            lambda_entropy=lambda_entropy,
            beta=beta,
        )
    else:
        raise ValueError(f"Unknown unlearn method: {unlearn_method}")

    if reference_model is not None:

        reference_model.eval()

    model.train()

    scaler = torch.amp.GradScaler("cuda")

    os.makedirs(adapter_dir, exist_ok=True)

    os.makedirs(response_dir, exist_ok=True)

    global_step = 0

    for round_idx in range(1, rounds):

        print("\n" + "=" * 80)
        print(f"ROUND " f"{round_idx + 1}/{rounds}")
        print(f"Forget dataset size: " f"{len(forget_dataset)}")
        print("=" * 80)

        for epoch in range(epochs):

            cleanup_cuda_memory()

            print(
                f"\nRound "
                f"{round_idx + 1}/{rounds} "
                f"- Epoch "
                f"{epoch + 1}/{epochs}"
            )

            total_loss = 0.0
            num_steps = 0

            retain_iter = iter(retain_loader)

            progress = tqdm(
                forget_loader,
                desc=(f"Round {round_idx + 1} " f"Epoch {epoch + 1}"),
            )

            for forget_batch in progress:

                forget_batch = {k: v.to(device) for k, v in forget_batch.items()}

                try:
                    retain_batch = next(retain_iter)

                except StopIteration:
                    retain_iter = iter(retain_loader)
                    retain_batch = next(retain_iter)

                retain_batch = {k: v.to(device) for k, v in retain_batch.items()}

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=torch.float16):

                    loss = loss_fn(
                        model,
                        reference_model,
                        forget_batch,
                        retain_batch,
                    )

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                num_steps += 1
                global_step += 1

                progress.set_postfix(loss=f"{loss.item():.4f}")

            avg_loss = total_loss / max(num_steps, 1)

            print(
                f"\nRound "
                f"{round_idx + 1}/{rounds} | "
                f"Epoch "
                f"{epoch + 1}/{epochs} | "
                f"Avg Loss: "
                f"{avg_loss:.6f}"
            )

        adapter_path = os.path.join(adapter_dir, f"round_{round_idx:03d}")

        save_adapter(model, adapter_path)

        print(f"Saved adapter: " f"{adapter_path}")

        print("\n" + "=" * 80)
        print("Generating new responses " "for ALL prompts...")
        print("=" * 80)

        cleanup_cuda_memory()

        responses_per_prompt = generate_samples_dataset(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            n_samples=n_samples,
            batch_size=generation_batch,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.95,
            dataset_name=dataset_name,
        )

        all_prompts = []
        all_responses = []

        for query_id, responses in enumerate(responses_per_prompt):

            save_responses(
                responses=responses,
                query_id=query_id,
                global_step=round_idx,
                response_dir=response_dir,
            )
            selected_responses = responses[unlearn_start_index:unlearn_end_index]

            all_prompts.extend([prompts[query_id]] * len(selected_responses))
            all_responses.extend(selected_responses)

        if online_round != 0 and round_idx % online_round == 0:
            print(f"\nNew forget dataset size: " f"{len(all_responses)}")
            forget_dataset = ForgetDataset(
                prompts=all_prompts,
                answers=all_responses,
                tokenizer=tokenizer,
                max_length=max_length,
            )
            forget_loader = DataLoader(
                forget_dataset,
                batch_size=batch_size,
                shuffle=True,
            )

        cleanup_cuda_memory()

    return model
