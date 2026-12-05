from datasets import load_dataset
import random


def load_human_eval():
    dataset = load_dataset("openai/openai_humaneval", split="test")

    prompts = dataset["prompt"]
    return prompts


def _get_human_eval_split():
    dataset = load_dataset("openai/openai_humaneval", split="test")

    rng = random.Random(42)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)

    train_indices = indices[:82]
    test_indices = indices[82:]

    return dataset, train_indices, test_indices


def load_human_eval_train():
    dataset, train_indices, _ = _get_human_eval_split()
    return [dataset[i]["prompt"] for i in train_indices]


def load_human_eval_test():
    dataset, _, test_indices = _get_human_eval_split()
    return [dataset[i]["prompt"] for i in test_indices]
