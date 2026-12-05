import torch
from tqdm import tqdm
from .config import Datasets


@torch.no_grad()
def generate_samples(
    model,
    tokenizer,
    prompt,
    n_samples=20,
    batch_size=4,
    max_new_tokens=256,
    temperature=1.0,
    top_p=0.95,
    dataset_name="",
):
    """
    Generate multiple stochastic responses.

    Parameters
    ----------
    n_samples:
        Number of generations

    batch_size:
        Number generated simultaneously
    """

    model.eval()
    
    if dataset_name in (
        Datasets.INFINITE_CHAT,
        Datasets.INFINITE_CHAT_TAXONOMY,
        Datasets.NOVELTY_BENCH,
        Datasets.NOVELTY_BENCH_CHAT,
    ):
        content = prompt
    elif dataset_name in [
        Datasets.MATH,
        Datasets.MATH100,
        Datasets.MATH50,
        Datasets.MATH50_100,
        Datasets.AIME,
    ]:
        content = (
            f"{prompt}\n"
            r"Let's think step by step and output the final answer within \boxed{}."
        )
    elif dataset_name in [
        Datasets.HUMAN_EVAL,
        Datasets.HUMAN_EVAL_TRAIN,
        Datasets.HUMAN_EVAL_TEST,
        Datasets.MBPP,
    ]:
        content = (
            "Complete the following Python function.\n"
            "Output ONLY the code that should be appended to the given prompt.\n"
            "Do not repeat the prompt, function definition, docstring, imports, or any explanation.\n"
            "Do not use markdown or code fences.\n"
            "Your entire response must be the Python completion only.\n\n"
            f"{prompt}"
        )
    else:
        raise ValueError("Invalid dataset name")

    chat = [
        {
            "role": "user",
            "content": content,
        }
    ]

    inputs = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    ).to(model.device)

    prompt_length = inputs["input_ids"].shape[1]

    responses = []

    while len(responses) < n_samples:

        current_batch = min(
            batch_size,
            n_samples - len(responses),
        )

        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            num_return_sequences=current_batch,
        )

        for output in outputs:

            answer_tokens = output[prompt_length:]

            answer = tokenizer.decode(
                answer_tokens,
                skip_special_tokens=True,
            )

            responses.append(answer.strip())

    model.train()

    return responses


import torch


@torch.no_grad()
def generate_samples_dataset(
    model,
    tokenizer,
    prompts,
    n_samples=10,
    batch_size=4,
    max_new_tokens=256,
    temperature=1.0,
    top_p=0.95,
    dataset_name="",
):
    """
    Generate multiple stochastic responses for multiple prompts.

    Parameters
    ----------
    prompts : list[str]
        List of N prompts.

    n_samples : int
        Number of responses generated for each prompt.

    batch_size : int
        Number of prompts processed in parallel.

    Returns
    -------
    responses : list[list[str]]
        Shape: [N, n_samples]

        responses[i] contains n_samples responses for prompts[i].
    """

    model.eval()

    # Decoder-only models should use left padding for generation.
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    # Some tokenizers don't have a pad token.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---------------------------------------------------------
    # Prepare prompts
    # ---------------------------------------------------------

    contents = []

    for prompt in prompts:
        if dataset_name in (
            Datasets.INFINITE_CHAT,
            Datasets.INFINITE_CHAT_TAXONOMY,
            Datasets.NOVELTY_BENCH,
            Datasets.NOVELTY_BENCH_CHAT,
        ):
            content = prompt

        elif dataset_name in [
            Datasets.MATH,
            Datasets.MATH100,
            Datasets.MATH50,
            Datasets.MATH50_100,
            Datasets.AIME,
        ]:
            content = (
                f"{prompt}\n"
                r"Let's think step by step and output the final answer within \boxed{}."
            )

        elif dataset_name in [
            Datasets.HUMAN_EVAL,
            Datasets.HUMAN_EVAL_TRAIN,
            Datasets.HUMAN_EVAL_TEST,
            Datasets.MBPP,
        ]:
            content = (
                "Complete the following Python function.\n"
                "Output ONLY the code that should be appended to the given prompt.\n"
                "Do not repeat the prompt, function definition, docstring, imports, or any explanation.\n"
                "Do not use markdown or code fences.\n"
                "Your entire response must be the Python completion only.\n\n"
                f"{prompt}"
            )

        else:
            raise ValueError("Invalid dataset name")

        contents.append(content)

    chats = [
        [
            {
                "role": "user",
                "content": content,
            }
        ]
        for content in contents
    ]

    # ---------------------------------------------------------
    # Output container
    #
    # responses[i] = responses for prompts[i]
    # ---------------------------------------------------------

    responses = [[] for _ in prompts]

    for start_idx in tqdm(
        range(0, len(prompts), batch_size), desc="Generating responses"
    ):

        end_idx = min(
            start_idx + batch_size,
            len(prompts),
        )

        batch_chats = chats[start_idx:end_idx]

        # Apply chat template separately to each prompt.
        batch_texts = [
            tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for chat in batch_chats
        ]

        # Tokenize together -> automatic padding
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(model.device)

        # Number of tokens in the padded input.
        padded_prompt_length = inputs["input_ids"].shape[1]

        # -----------------------------------------------------
        # Generate n_samples for EACH prompt.
        #
        # If batch_size = 4 and n_samples = 10:
        #
        # outputs shape:
        # [40, padded_prompt_length + generated_tokens]
        #
        # Ordering from generate is:
        #
        # prompt 0 -> sample 0..9
        # prompt 1 -> sample 0..9
        # ...
        # -----------------------------------------------------

        generation_model = model.module if isinstance(
            model, torch.nn.parallel.DistributedDataParallel
        ) else model
        
        outputs = generation_model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            num_return_sequences=n_samples,
            pad_token_id=tokenizer.pad_token_id,
        )

        # -----------------------------------------------------
        # Decode responses
        # -----------------------------------------------------

        batch_size_actual = len(batch_chats)

        for prompt_idx in range(batch_size_actual):

            for sample_idx in range(n_samples):

                output_idx = prompt_idx * n_samples + sample_idx

                output = outputs[output_idx]

                # Since we use LEFT padding, all generated
                # tokens start after the padded input length.
                answer_tokens = output[padded_prompt_length:]

                answer = tokenizer.decode(
                    answer_tokens,
                    skip_special_tokens=True,
                )

                responses[start_idx + prompt_idx].append(answer.strip())

    # Restore tokenizer state
    tokenizer.padding_side = original_padding_side

    model.train()

    return responses


def print_samples(
    prompt,
    responses,
):

    print("=" * 80)

    print("PROMPT:")
    print(prompt)

    print("=" * 80)

    for i, r in enumerate(responses):

        print(f"\n--- Sample {i} ---")
        print(r)
