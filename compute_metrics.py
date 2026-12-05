import json
import re
from pathlib import Path
from src.dataset.infinite_chats import load_infinite_chats, load_infinite_chats_taxonomy
from src.reward_models.skywork import SkyworkRewardModel, SkyworkRewardModelNames
from src.reward_models.armo import ArmoRewardModel
from utils import split_aut_response
from tqdm import tqdm
from src.judge import evaluate_response
from openai import OpenAI
from dotenv import load_dotenv
import os
import httpx
from openai import OpenAI
from src.metrics import self_bleu
from src.metrics import average_pairwise_similarity
from src.dataset.math import (
    load_math_answers,
    load_math50_100_answers,
    load_math400_answers,
)
from src.dataset.aime import load_aime_answers
from src.dataset.novelty_bench import load_novelty_bench, load_novelty_bench_wildchat
from src.eval_math import extract_boxed_answer, grade_answer
from src.config import Datasets
import random

RESPONSE_PATTERN = re.compile(r"query_(\d+)_step_(\d+)(?:_target_(\d+))?\.json$")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def get_response_info(response_file):
    match = RESPONSE_PATTERN.match(response_file.name)

    if match is None:
        return None

    query_id = int(match.group(1))
    step = int(match.group(2))

    target_query_id = int(match.group(3)) if match.group(3) is not None else query_id

    return query_id, step, target_query_id


def calculate_metrics(
    responses,
    target_query_id,
    metrics,
    metric_funcs,
    dataset_name,
):
    """
    Calculate only metrics that don't already exist.
    """
    for name, func in metric_funcs.items():
        if name in metrics:
            continue

        metrics[name] = func(
            responses,
            metrics.get("embeddings", []),
            target_query_id,
            dataset_name,
        )

    return metrics


def main(metric_funcs, experiment_paths=[], rounds=None, experiments_dir="experiments"):
    experiments_dir = Path(experiments_dir)

    for i, exp_dir in enumerate(experiment_paths):
        exp_dir = experiments_dir / exp_dir

        config_path = exp_dir / "config" / "config.json"
        response_dir = exp_dir / "responses"

        if not config_path.exists() or not response_dir.exists():
            continue

        config = load_json(config_path)

        if rounds == None:
            response_files = response_dir.glob("query_*_step_*.json")
        else:
            response_files = [
                path
                for round in rounds[i]
                for path in response_dir.glob(f"query_*_step_{round:06d}.json")
            ]
        for response_file in tqdm(
            sorted(response_files),
            desc=f"Processing {exp_dir.name}",
        ):
            info = get_response_info(response_file)

            if info is None:
                continue

            query_id, step, target_query_id = info

            responses = load_json(response_file)

            # AUT responses require special parsing
            if config.get("dataset") == "aut":
                responses = split_aut_response(responses)

            metrics_file = response_file.with_suffix(".metrics.json")

            # Load existing metrics if available
            metrics = load_json(metrics_file) if metrics_file.exists() else {}

            # Calculate only missing metrics
            metrics = calculate_metrics(
                responses,
                target_query_id,
                metrics,
                metric_funcs,
                config["dataset"],
            )

            # Save metrics
            save_json(metrics_file, metrics)


class Resources:
    _infinite_chats = None
    _infinite_chats_taxonomy = None
    _novelty_bench = None
    _novelty_bench_wildchat = None
    _math_answers = None
    _math50_100_answers = None
    _math400_answers = None
    _aime_answers = None
    _skywork = None
    _armo = None
    _client = None

    @classmethod
    def infinite_chats(cls):
        if cls._infinite_chats is None:
            cls._infinite_chats = load_infinite_chats()
        return cls._infinite_chats

    @classmethod
    def infinite_chats_taxonomy(cls):
        if cls._infinite_chats_taxonomy is None:
            cls._infinite_chats_taxonomy = load_infinite_chats_taxonomy()
        return cls._infinite_chats_taxonomy

    @classmethod
    def novelty_bench(cls):
        if cls._novelty_bench is None:
            cls._novelty_bench = load_novelty_bench()
        return cls._novelty_bench

    @classmethod
    def novelty_bench_wildchat(cls):
        if cls._novelty_bench_wildchat is None:
            cls._novelty_bench_wildchat = load_novelty_bench_wildchat()
        return cls._novelty_bench_wildchat

    @classmethod
    def math_answers(cls):
        if cls._math_answers is None:
            cls._math_answers = load_math_answers()
        return cls._math_answers

    @classmethod
    def math400_answers(cls):
        if cls._math400_answers is None:
            cls._math400_answers = load_math400_answers()
        return cls._math400_answers

    @classmethod
    def aime_answers(cls):
        if cls._aime_answers is None:
            cls._aime_answers = load_aime_answers()
        return cls._aime_answers

    @classmethod
    def math50_100_answers(cls):
        if cls._math50_100_answers is None:
            cls._math50_100_answers = load_math50_100_answers()
        return cls._math50_100_answers

    @classmethod
    def skywork(cls):
        if cls._skywork is None:
            cls._skywork = SkyworkRewardModel(
                model_name=SkyworkRewardModelNames.LLAMA_3_1_8B_40M
            )
        return cls._skywork

    @classmethod
    def armo(cls):
        if cls._armo is None:
            cls._armo = ArmoRewardModel()
        return cls._armo

    @classmethod
    def client(cls):
        if cls._client is None:
            load_dotenv()
            api_key = os.getenv("OPENROUTER_API_KEY")

            proxy = "socks5://127.0.0.1:1080"

            http_client = httpx.Client(proxy=proxy, timeout=60.0)

            cls._client = OpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
                http_client=http_client,
            )

        return cls._client


def get_dataset(dataset_name):
    if dataset_name == Datasets.INFINITE_CHAT:
        return Resources.infinite_chats()
    elif dataset_name == Datasets.NOVELTY_BENCH:
        return Resources.novelty_bench()
    elif dataset_name == Datasets.NOVELTY_BENCH_CHAT:
        return Resources.novelty_bench_wildchat()
    elif dataset_name == Datasets.INFINITE_CHAT_TAXONOMY:
        return Resources.infinite_chats_taxonomy()
    elif dataset_name == Datasets.MATH50_100:
        return Resources.math50_100_answers()
    elif dataset_name == Datasets.MATH100:
        return Resources.math_answers()
    elif dataset_name == Datasets.MATH400:
        return Resources.math400_answers()
    elif dataset_name == Datasets.AIME:
        return Resources.aime_answers()
    else:
        raise ValueError("Invalid dataset name: " + dataset_name)


def get_skywork(response, query_id, dataset_name):
    prompt = get_dataset(dataset_name)[query_id]
    return Resources.skywork().get_reward(prompt, response)


def get_armo(response, query_id, dataset_name):
    prompt = get_dataset(dataset_name)[query_id]
    return Resources.armo().get_reward(prompt, response)


def evaluate_quality(response, query_id, dataset_name):
    prompt = get_dataset(dataset_name)[query_id]

    return evaluate_response(
        prompt=prompt,
        response=response,
        client=Resources.client(),
        model="google/gemini-3.7-flash",
    )


def get_embeddings(texts, model="openai/text-embedding-3-small"):
    embeddings = [None] * len(texts)

    valid_indices = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]

    if not valid_indices:
        return embeddings

    valid_texts = [texts[i] for i in valid_indices]

    response = Resources.client().embeddings.create(model=model, input=valid_texts)

    for idx, item in zip(valid_indices, response.data):
        embeddings[idx] = item.embedding

    return embeddings


def get_corrects(responses, query_id, dataset_name):
    ground_truth = get_dataset(dataset_name)[query_id]

    corrects = 0
    for respoonse in responses:
        predicted = extract_boxed_answer(respoonse)

        if grade_answer(predicted, ground_truth):
            corrects += 1

    return corrects


if __name__ == "__main__":

    experiment_paths = [
        "20261002_2350",
        "20261002_2307",
        "20261002_2322",
        "20261003_0037",
        "20261003_0055",
        "20261003_0112",
        "20261003_0942",
        "20261003_0959",
        "20261003_0129",
        "20261003_1015",
        "20261003_1034",
        "20261003_0236",
    ]

    rounds = [
        [4],
        [4],
        [4],
        [7],
        [7],
        [7],
        [1],
        [1],
        [1],
        [4],
        [4],
        [4],
    ]

    metric_funcs = {
        "self_bleu": lambda responses, embeddings, query_id, dataset_name: self_bleu(
            responses
        ),
        "embeddings": lambda responses, embeddings, query_id, dataset_name: get_embeddings(
            responses
        ),
        "sim": lambda responses, embeddings, query_id, dataset_name: average_pairwise_similarity(
            embeddings
        ),
        # "skywork-llama": lambda responses, embeddings, query_id: [
        #     get_skywork(response, query_id) for response in responses
        # ],
        # "armo": lambda responses, embeddings, query_id, dataset_name: [
        #     get_armo(response, query_id, dataset_name) for response in responses
        # ],
        # "judge-quality": lambda responses, embeddings, query_id, dataset_name: (
        #     [evaluate_quality(random.choice(responses), query_id, dataset_name)]
        #     if responses
        #     else []
        # ),
        # "judge-quality": lambda x, embeddings, q, dataset_name: [
        #     evaluate_quality(x[0], q, dataset_name)  if len(x) else 0
        # ],
        # "corrects": lambda responses, embeddings, query_id, dataset_name: get_corrects(
        #     responses, query_id, dataset_name
        # ),
    }

    main(metric_funcs, experiment_paths, rounds)
