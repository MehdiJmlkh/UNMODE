import gc
import os
import re

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from .config import Datasets
from .utils import load_dataset, save_responses


def prepare_prompts(prompts, dataset_name):

    contents = []

    for prompt in prompts:

        if dataset_name in (
            Datasets.INFINITE_CHAT,
            Datasets.INFINITE_CHAT_TAXONOMY,
            Datasets.NOVELTY_BENCH,
            Datasets.NOVELTY_BENCH_CHAT,
        ):
            content = prompt

        elif dataset_name in (
            Datasets.MATH,
            Datasets.MATH100,
            Datasets.MATH400,
            Datasets.MATH50,
            Datasets.MATH50_100,
            Datasets.AIME,
        ):
            content = (
                f"{prompt}\n"
                r"Let's think step by step and output the final answer "
                r"within \boxed{}."
            )

        elif dataset_name in (
            Datasets.HUMAN_EVAL,
            Datasets.HUMAN_EVAL_TRAIN,
            Datasets.HUMAN_EVAL_TEST,
            Datasets.MBPP,
        ):
            content = (
                "Complete the following Python function.\n"
                "Output ONLY the code that should be appended to the given prompt.\n"
                "Do not repeat the prompt, function definition, docstring, imports, "
                "or any explanation.\n"
                "Do not use markdown or code fences.\n"
                "Your entire response must be the Python completion only.\n\n"
                f"{prompt}"
            )

        else:
            raise ValueError(f"Invalid dataset: {dataset_name}")

        contents.append(content)

    return contents


def make_chat_prompts(tokenizer, contents):

    chats = [[{"role": "user", "content": content}] for content in contents]

    return [
        tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for chat in chats
    ]


def get_adapter_path(
    experiment_dir, round_idx, prompt_id=None, trainer_checkpoint=False
):
    if trainer_checkpoint:
        adapter_path = os.path.join(experiment_dir, "checkpoints")
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(
                f"LoRA adapter checkpoint not found:\n{adapter_path}"
            )

        return adapter_path
    else:
        if round_idx == 0 or experiment_dir == None:
            return None

        if prompt_id is None:
            adapter_path = os.path.join(
                experiment_dir,
                "adapters",
                f"round_{round_idx:03d}",
            )
        else:
            adapter_path = os.path.join(
                experiment_dir,
                "adapters",
                f"query_{prompt_id:03d}_round_{round_idx:03d}.json",
            )
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(f"LoRA adapter not found:\n{adapter_path}")

        return adapter_path


def generate_vllm(
    experiment_dir: str,
    round_idx: int,
    model_name: str,
    dataset_name: str,
    lora_rank: int,
    n_samples: int,
    temperature: float,
    max_new_tokens: int,
    save_path: str = None,
    prompt_id: int = None,
    seed: int = 0,
    gpu_memory_utilization: float = 0.90,
    trainer_checkpoint=False,
):
    adapter_path = get_adapter_path(
        experiment_dir,
        round_idx,
        prompt_id,
        trainer_checkpoint,
    )

    print("=" * 100)
    print(f"Generation round: {round_idx}")

    if adapter_path is None:
        print("Model: BASE MODEL")
    else:
        print(f"Model: {model_name}")
        print(f"LoRA:  {adapter_path}")

    print("=" * 100)

    dataset = load_dataset(dataset_name)
    prompts = list(dataset)

    if prompt_id is not None:
        prompts = prompts[prompt_id : prompt_id + 1]

    print(f"Number of prompts: {len(prompts)}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    contents = prepare_prompts(prompts, dataset_name)
    batch_texts = make_chat_prompts(tokenizer, contents)

    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs available.")

    print(f"Using {num_gpus} GPUs for vLLM")

    llm = LLM(
        model=model_name,
        tensor_parallel_size=num_gpus,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        seed=seed,
        enable_lora=adapter_path is not None,
        max_lora_rank=lora_rank,
        disable_custom_all_reduce=True,
        # max_model_len=1024,
    )

    lora_request = None

    if adapter_path is not None:

        lora_request = LoRARequest(
            "unlearning_adapter",
            1,
            adapter_path,
        )

    sampling_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_new_tokens,
    )

    print("=" * 100)
    print("Generating...")
    print("=" * 100)

    outputs = llm.generate(
        batch_texts,
        sampling_params,
        lora_request=lora_request,
    )

    if save_path:
        response_dir = os.path.join(save_path, "responses")
        os.makedirs(response_dir, exist_ok=True)
    else:
        response_dir = None

    all_responses = []

    for query_id, output in enumerate(outputs):

        responses = [completion.text.strip() for completion in output.outputs]
        all_responses.append(responses)

        if response_dir:
            save_responses(
                responses=responses,
                query_id=query_id if prompt_id == None else prompt_id,
                global_step=round_idx,
                response_dir=response_dir,
            )

    del llm
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    return all_responses


def generate_vllm_different_loras(
    experiment_dir: str,
    round_idx: int,
    model_name: str,
    dataset_name: str,
    lora_rank: int,
    n_samples: int,
    temperature: float,
    max_new_tokens: int,
    save_path: str = None,
    seed: int = 0,
    gpu_memory_utilization: float = 0.90,
):
    print("=" * 100)
    print(f"Generation round: {round_idx}")
    print("Model: different LoRA adapter for each prompt")
    print("=" * 100)

    dataset = load_dataset(dataset_name)
    prompts = list(dataset)

    print(f"Number of prompts: {len(prompts)}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    contents = prepare_prompts(prompts, dataset_name)
    batch_texts = make_chat_prompts(tokenizer, contents)

    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs available.")

    print(f"Using {num_gpus} GPUs for vLLM")

    # ------------------------------------------------------------------
    # Create one LoRA request per prompt
    # ------------------------------------------------------------------
    lora_requests = []

    for prompt_id in range(len(prompts)):
        adapter_path = get_adapter_path(
            experiment_dir=experiment_dir,
            round_idx=round_idx,
            prompt_id=prompt_id,
        )

        print(f"Prompt {prompt_id:03d}: {adapter_path}")

        lora_requests.append(
            LoRARequest(
                lora_name=f"adapter_{prompt_id:03d}",
                lora_int_id=prompt_id + 1,
                lora_path=adapter_path,
            )
        )

    # ------------------------------------------------------------------
    # Load vLLM once
    # ------------------------------------------------------------------
    max_loras = len(prompts)
    llm = LLM(
        model=model_name,
        tensor_parallel_size=num_gpus,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        seed=seed,
        enable_lora=True,
        max_lora_rank=lora_rank,
        max_loras=max_loras,
        disable_custom_all_reduce=True,
    )

    sampling_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_new_tokens,
    )

    print("=" * 100)
    print("Generating...")
    print("=" * 100)

    # Each prompt gets its corresponding LoRA adapter.
    outputs = llm.generate(
        batch_texts,
        sampling_params,
        lora_request=lora_requests,
    )

    # ------------------------------------------------------------------
    # Save responses
    # ------------------------------------------------------------------
    if save_path:
        response_dir = os.path.join(save_path, "responses")
        os.makedirs(response_dir, exist_ok=True)
    else:
        response_dir = None

    all_responses = []

    for query_id, output in enumerate(outputs):

        responses = [completion.text.strip() for completion in output.outputs]

        all_responses.append(responses)

        if response_dir:
            save_responses(
                responses=responses,
                query_id=query_id,
                global_step=round_idx,
                response_dir=response_dir,
            )

    del llm
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    return all_responses


def parse_responses(text):
    pattern = re.compile(
        r"<response>\s*(.*?)\s*</response>",
        re.DOTALL,
    )

    return [match.group(1).strip() for match in pattern.finditer(text)]


def generate_sequence(
    experiment_dir: str,
    round_idx: int,
    model_name: str,
    dataset_name: str,
    lora_rank: int,
    n_samples: int,
    temperature: float,
    max_new_tokens: int,
    save_path: str = None,
    seed: int = 0,
    gpu_memory_utilization: float = 0.90,
    system_prompt: str = "",
):
    adapter_path = get_adapter_path(experiment_dir=experiment_dir, round_idx=round_idx)

    print("=" * 100)

    if adapter_path is None:
        print("Model: BASE MODEL")
        round_idx = 0
    else:
        print(f"Generation round: {round_idx}")
        print(f"Model: {model_name}")
        print(f"LoRA:  {adapter_path}")

    print("=" * 100)

    dataset = load_dataset(dataset_name)
    prompts = list(dataset)

    print(f"Number of prompts: {len(prompts)}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    contents = prepare_prompts(prompts, dataset_name)

    batch_texts = []

    for content in contents:
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": content,
            },
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        batch_texts.append(prompt)

    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs available.")

    print(f"Using {num_gpus} GPUs for vLLM")

    sequence_max_tokens = (max_new_tokens + 10) * n_samples

    llm = LLM(
        model=model_name,
        tensor_parallel_size=num_gpus,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        seed=seed,
        enable_lora=adapter_path is not None,
        max_lora_rank=lora_rank,
        disable_custom_all_reduce=True,
    )

    lora_request = None

    if adapter_path is not None:
        lora_request = LoRARequest(
            lora_name="sequence_adapter",
            lora_int_id=1,
            lora_path=adapter_path,
        )

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=sequence_max_tokens,
    )

    print("=" * 100)
    print("Generating...")
    print("=" * 100)

    outputs = llm.generate(
        batch_texts,
        sampling_params,
        lora_request=lora_request,
    )

    if save_path:
        response_dir = os.path.join(
            save_path,
            "responses",
        )
        os.makedirs(response_dir, exist_ok=True)
    else:
        response_dir = None

    all_responses = []

    for query_id, output in enumerate(outputs):

        text = output.outputs[0].text

        responses = parse_responses(text)

        if len(responses) != n_samples:
            print(
                f"Warning for query {query_id}: "
                f"expected {n_samples} responses "
                f"but got {len(responses)}"
            )
            print(text)

        all_responses.append(responses)

        if response_dir:
            save_responses(
                responses=responses,
                query_id=query_id,
                global_step=round_idx,
                response_dir=response_dir,
            )

    del llm
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    return all_responses


def generate_sequence_different_loras(
    experiment_dir: str,
    round_idx: int,
    model_name: str,
    dataset_name: str,
    lora_rank: int,
    n_samples: int,
    temperature: float,
    max_new_tokens: int,
    save_path: str = None,
    seed: int = 0,
    gpu_memory_utilization: float = 0.90,
    system_prompt: str = "",
):
    print("=" * 100)
    print(f"Generation round: {round_idx}")
    print("Model: different LoRA adapter for each prompt")
    print("=" * 100)

    dataset = load_dataset(dataset_name)
    prompts = list(dataset)

    print(f"Number of prompts: {len(prompts)}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    contents = prepare_prompts(prompts, dataset_name)

    batch_texts = []

    for content in contents:
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": content,
            },
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        batch_texts.append(prompt)

    num_gpus = torch.cuda.device_count()

    if num_gpus == 0:
        raise RuntimeError("No CUDA GPUs available.")

    print(f"Using {num_gpus} GPUs for vLLM")

    # ------------------------------------------------------------------
    # Create one LoRA request per prompt
    # ------------------------------------------------------------------
    lora_requests = []

    for prompt_id in range(len(prompts)):
        adapter_path = get_adapter_path(
            experiment_dir=experiment_dir,
            round_idx=round_idx,
            prompt_id=prompt_id,
        )

        print(f"Prompt {prompt_id:03d}: {adapter_path}")

        lora_requests.append(
            LoRARequest(
                lora_name=f"adapter_{prompt_id:03d}",
                lora_int_id=prompt_id + 1,
                lora_path=adapter_path,
            )
        )

    sequence_max_tokens = (max_new_tokens + 10) * n_samples

    max_loras = len(prompts)
    llm = LLM(
        model=model_name,
        tensor_parallel_size=num_gpus,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        seed=seed,
        enable_lora=True,
        max_lora_rank=lora_rank,
        max_loras=max_loras,
        disable_custom_all_reduce=True,
    )

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=sequence_max_tokens,
    )

    print("=" * 100)
    print("Generating...")
    print("=" * 100)

    # Each prompt receives its corresponding LoRA adapter.
    outputs = llm.generate(
        batch_texts,
        sampling_params,
        lora_request=lora_requests,
    )

    if save_path:
        response_dir = os.path.join(
            save_path,
            "responses",
        )
        os.makedirs(response_dir, exist_ok=True)
    else:
        response_dir = None

    all_responses = []

    for query_id, output in enumerate(outputs):

        text = output.outputs[0].text

        responses = parse_responses(text)

        if len(responses) != n_samples:
            print(
                f"Warning for query {query_id}: "
                f"expected {n_samples} responses "
                f"but got {len(responses)}"
            )
            print(text)

        all_responses.append(responses)

        if response_dir:
            save_responses(
                responses=responses,
                query_id=query_id,
                global_step=round_idx,
                response_dir=response_dir,
            )

    del llm
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    return all_responses
