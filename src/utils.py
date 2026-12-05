import os
import json
import torch
import gc
from datetime import datetime
from zoneinfo import ZoneInfo
import os
import random
import numpy as np
import torch
from .dataset.infinite_chats import load_infinite_chats, load_infinite_chats_taxonomy
from .dataset.novelty_bench import load_novelty_bench, load_novelty_bench_wildchat
from .dataset.math import load_math, load_math50_100, load_math100, load_math400
from .dataset.aut import load_aut
from .dataset.human_eval import load_human_eval, load_human_eval_train, load_human_eval_test
from .dataset.mbpp import load_mbpp
from .config import Datasets
from .dataset.aime import load_aime


def save_responses(responses, query_id, global_step, response_dir="outputs/responses"):
    response_path = os.path.join(
        response_dir,
        f"query_{query_id:03d}_step_{global_step:06d}.json",
    )

    with open(response_path, "w") as f:
        json.dump(
            responses,
            f,
            indent=2,
            ensure_ascii=False,
        )


def cleanup_cuda_memory():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def current_datatime():
    timestamp = (
        datetime.now(ZoneInfo("UTC"))
        .astimezone(ZoneInfo("Asia/Tehran"))
        .strftime("%Y%m%d_%H%M")
    )

    return timestamp


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed.
        deterministic: If True, use deterministic CUDA algorithms
                       (slower but more reproducible).
    """
    # Python
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset(dataset_name):
    """
    Load the dataset according to config.dataset.
    """

    if dataset_name == "aut":
        return load_aut(n=None)

    elif dataset_name == Datasets.INFINITE_CHAT:
        return load_infinite_chats()

    elif dataset_name == Datasets.NOVELTY_BENCH:
        return load_novelty_bench()

    elif dataset_name == Datasets.INFINITE_CHAT_TAXONOMY:
        return load_infinite_chats_taxonomy()

    elif dataset_name == Datasets.NOVELTY_BENCH_CHAT:
        return load_novelty_bench_wildchat()

    elif dataset_name == Datasets.MATH:
        return load_math()
    
    elif dataset_name == Datasets.MATH100:
        return load_math100()
    
    elif dataset_name == Datasets.MATH400:
        return load_math400()

    elif dataset_name == Datasets.MATH50_100:
        return load_math50_100()

    elif dataset_name == Datasets.HUMAN_EVAL_TRAIN:
        return load_human_eval_train()
    
    elif dataset_name == Datasets.HUMAN_EVAL_TEST:
        return load_human_eval_test()

    elif dataset_name == Datasets.HUMAN_EVAL:
        return load_human_eval()

    elif dataset_name == Datasets.MBPP:
        return load_mbpp()
    
    elif dataset_name == Datasets.AIME:
        return load_aime()

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def load_responses(
    response_dir,
    global_step,
    num_prompts,
):
    responses_per_prompt = []

    for query_id in range(num_prompts):

        path = os.path.join(
            response_dir,
            f"query_{query_id:03d}_step_{global_step:06d}.json",
        )

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing response file: {path}"
            )

        with open(path, "r") as f:
            data = json.load(f)

        # depending on your save format
        if isinstance(data, dict):
            responses = data["responses"]
        else:
            responses = data

        responses_per_prompt.append(responses)

    return responses_per_prompt