import argparse
import json
import os

import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)

from transformers.models.llama import modeling_llama
from vllm import LLM, SamplingParams

# ArmoRM compatibility with newer Transformers
if not hasattr(modeling_llama, "LLAMA_INPUTS_DOCSTRING"):
    modeling_llama.LLAMA_INPUTS_DOCSTRING = ""


# ArmoRM used by the paper for open-ended tasks.
REWARD_MODEL_NAME = "RLHFlow/ArmoRM-Llama3-8B-v0.1"


class ArmoRM:
    def __init__(self, model_name=REWARD_MODEL_NAME):

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            trust_remote_code=True,
        )

        self.model.eval()

    @torch.inference_mode()
    def score(
        self,
        prompts,
        responses,
        batch_size=64,
    ):
        scores = []

        for start in tqdm(range(0, len(responses), batch_size), desc="Processing batches"):
            
            p_batch = prompts[start : start + batch_size]
            r_batch = responses[start : start + batch_size]

            conversations = [
                [
                    {
                        "role": "user",
                        "content": p,
                    },
                    {
                        "role": "assistant",
                        "content": r,
                    },
                ]
                for p, r in zip(p_batch, r_batch)
            ]

            texts = [
                self.tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                for conversation in conversations
            ]

            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            )

            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            outputs = self.model(**inputs)

            scores.extend(outputs.score.float().cpu().tolist())

        return torch.tensor(scores)


def select_divpo_pair(
    prompt,
    responses,
    reward_scores,
    diversity_scores,
    rho=0.3,
):
    """
    Implements Algorithm 1.

    Chosen:
        high reward + maximum diversity

    Rejected:
        low reward + minimum diversity
    """

    n = len(responses)

    assert len(reward_scores) == n
    assert len(diversity_scores) == n

    s_min = reward_scores.min()
    s_max = reward_scores.max()

    reward_range = s_max - s_min

    # Degenerate case: all rewards identical.
    if reward_range < 1e-8:

        chosen_indices = torch.arange(n)
        rejected_indices = torch.arange(n)

    else:

        chosen_threshold = s_max - rho * reward_range

        rejected_threshold = s_min + rho * reward_range

        chosen_indices = torch.where(reward_scores >= chosen_threshold)[0]

        rejected_indices = torch.where(reward_scores <= rejected_threshold)[0]

    # Safety for small pools.
    if len(chosen_indices) == 0:
        chosen_indices = torch.tensor([reward_scores.argmax().item()])

    if len(rejected_indices) == 0:
        rejected_indices = torch.tensor([reward_scores.argmin().item()])

    # Most diverse high-quality response.
    chosen_local = diversity_scores[chosen_indices].argmax()

    chosen_idx = chosen_indices[chosen_local].item()

    # Least diverse low-quality response.
    rejected_local = diversity_scores[rejected_indices].argmin()

    rejected_idx = rejected_indices[rejected_local].item()

    # Avoid identical pair.
    if chosen_idx == rejected_idx:

        sorted_rewards = torch.argsort(reward_scores)

        rejected_idx = sorted_rewards[0].item()

        if rejected_idx == chosen_idx:
            rejected_idx = sorted_rewards[1].item()

    return {
        "prompt": prompt,
        "chosen": responses[chosen_idx],
        "rejected": responses[rejected_idx],
        "chosen_reward": reward_scores[chosen_idx].item(),
        "rejected_reward": reward_scores[rejected_idx].item(),
        "chosen_diversity": diversity_scores[chosen_idx].item(),
        "rejected_diversity": diversity_scores[rejected_idx].item(),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--rho", type=float, default=0.3)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.92)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)

    args = parser.parse_args()

    model_name = args.model.replace("/", "-")
    responses_path = f"src/divpo/responses/{args.dataset}_{model_name}_temp_{args.temperature}.json"
    pairs_path = f"src/divpo/pairs/{args.dataset}_{model_name}_rho_{args.rho}_temp_{args.temperature}.jsonl"
    reward_path = f"src/divpo/rewards/{args.dataset}_{model_name}_temp_{args.temperature}.pt"

    dataset = load_dataset(
        "json",
        data_files=f"src/divpo/dataset/{args.dataset}.jsonl",
        split="train",
    )

    raw_prompts = dataset["prompt"]

    if os.path.exists(responses_path):
        print(f"Loading existing responses from {responses_path}")

        with open(responses_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        all_responses = [item["responses"] for item in data]
        all_log_probs = [item["log_probs"] for item in data]

    else:
        print(f"Loading {args.model} with vLLM...")

        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            trust_remote_code=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt in raw_prompts
        ]

        sampling_params = SamplingParams(
            n=args.n,
            temperature=args.temperature,
            top_p=1.0,
            max_tokens=args.max_new_tokens,
            logprobs=1,
        )

        print(f"Generating {args.n} responses " f"for {len(prompts)} prompts...")

        outputs = llm.generate(prompts, sampling_params)

        all_responses = []
        all_log_probs = []

        for output in outputs:
            responses = []
            log_probs = []

            for completion in output.outputs:
                responses.append(completion.text)

                # Log probability of the sampled tokens.
                token_log_probs = [
                    token_logprob[token_id].logprob
                    for token_id, token_logprob in zip(
                        completion.token_ids,
                        completion.logprobs,
                    )
                ]

                # Same length-normalized score as sequence_logprobs().
                if token_log_probs:
                    log_prob = sum(token_log_probs) / len(token_log_probs)
                else:
                    log_prob = 0.0

                log_probs.append(log_prob)

            all_responses.append(responses)
            all_log_probs.append(log_probs)

        data = [
            {
                "query_id": query_id,
                "responses": responses,
                "log_probs": log_probs,
            }
            for query_id, (responses, log_probs) in enumerate(
                zip(all_responses, all_log_probs)
            )
        ]

        os.makedirs(os.path.dirname(responses_path), exist_ok=True)

        with open(responses_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"Saved responses to {responses_path}")

        del llm
        torch.cuda.empty_cache()

    # Use the same chat-templated prompts for pair construction
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for prompt in raw_prompts
    ]

    reward_model = ArmoRM()

    # --------------------------------------------------------
    # DivPO Algorithm 1
    # --------------------------------------------------------

    flat_prompts = []
    flat_responses = []

    for prompt, responses in zip(raw_prompts, all_responses):
        flat_prompts.extend([prompt] * len(responses))
        flat_responses.extend(responses)


    if os.path.exists(reward_path):
        reward_scores = torch.load(
            reward_path,
            map_location="cpu",
            weights_only=True,
        )
        print(f"Loaded cached reward scores from {reward_path}")
    else:
        reward_scores = reward_model.score(
            flat_prompts,
            flat_responses,
            batch_size=args.batch_size,
        )

        torch.save(reward_scores.cpu(), reward_path)
        print(f"Saved reward scores to {reward_path}")

    diversity_scores = -torch.tensor(
        [log_prob for log_probs in all_log_probs for log_prob in log_probs]
    )

    preference_pairs = []

    offset = 0

    for prompt, responses in tqdm(
        zip(prompts, all_responses),
        total=len(prompts),
        desc="Building DivPO pairs",
    ):
        n_responses = len(responses)

        prompt_rewards = reward_scores[offset : offset + n_responses]

        prompt_diversity = diversity_scores[offset : offset + n_responses]

        pair = select_divpo_pair(
            prompt=prompt,
            responses=responses,
            reward_scores=prompt_rewards,
            diversity_scores=prompt_diversity,
            rho=args.rho,
        )

        preference_pairs.append(pair)

        offset += n_responses

    os.makedirs(os.path.dirname(pairs_path) or ".", exist_ok=True)

    with open(pairs_path, "w", encoding="utf-8") as f:
        for item in preference_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(preference_pairs)} DivPO pairs to {pairs_path}")


if __name__ == "__main__":
    main()
