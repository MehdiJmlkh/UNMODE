from dataclasses import asdict, dataclass


class LoraTargets:
    ALL = "all"
    LM_HEAD = "lm_head"


class Datasets:
    MATH = "math"
    MATH50 = "math50"
    MATH100 = "math100"
    MATH400 = "math400"
    MATH50_100 = "math50_100"
    AIME = "aime"
    INFINITE_CHAT = "infinite_chats"
    INFINITE_CHAT_TAXONOMY = "infinite_chats_taxonomy"
    NOVELTY_BENCH = "novelty_bench"
    NOVELTY_BENCH_CHAT = "novelty_bench_chat"
    HUMAN_EVAL = "human_eval"
    HUMAN_EVAL_TRAIN = "human_eval_train"
    HUMAN_EVAL_TEST = "human_eval_test"
    MBPP = "mbpp"


class Methods:
    OVERRIDE = "override"
    SEQUENCE = "sequence"
    VERBALIZED = "verbalized"
    UNILOGIT_DATASET = "unilogit-dataset"
    UNILOGIT_SAMPLE = "unilogit-sample"
    DIVPO = "divpo"
    
class UnlearnMethods:
    UNILOGIT = "unilogit"
    NPO = "npo"


def get_default_max_new_token(dataset_name):
    if Datasets.INFINITE_CHAT in dataset_name or Datasets.NOVELTY_BENCH in dataset_name:
        return 256

    if dataset_name in [
        Datasets.MBPP,
        Datasets.HUMAN_EVAL,
        Datasets.HUMAN_EVAL_TRAIN,
        Datasets.HUMAN_EVAL_TEST,
    ]:
        return 512
    
    if Datasets.MBPP in dataset_name:
        return 512
    
    if dataset_name in [Datasets.MATH100, Datasets.MATH400, Datasets.AIME]:
        return 2048

    raise ValueError(f"Invalid dataset name: {dataset_name}")


@dataclass
class Config:
    method: str = "unilogit-sample"
    unlearn_method: str = UnlearnMethods.UNILOGIT
    dataset: str = Datasets.HUMAN_EVAL_TRAIN

    model_name: str = "Qwen/Qwen3-8B"  # "google/gemma-4-E4B-it"

    retain_dataset_name: str = "tatsu-lab/alpaca"
    num_responses: int = 10

    n_samples: int = 1
    generation_batch: int = 32
    max_new_tokens: int = get_default_max_new_token(dataset)
    max_length: int = 512 + max_new_tokens
    temperature_base: float = 1.0

    rounds: int = 10
    epochs: int = 2
    batch_size: int = 1
    lr: float = 5e-7

    lambda_forget: float = 1.0
    lambda_retain: float = 0.0
    lambda_kl_forget: float = 0.0
    lambda_kl_retain: float = 0.0
    lambda_entropy: float = 0.0
    beta: float = 0.1

    unlearn_start_index: int = 0
    unlearn_end_index: int = 1

    online_round: int = 1

    lora_targets: str = LoraTargets.ALL
    lora_rank: int = 16
    lora_alpha: int = 32

    checkpoint_path: str = None
    pretrained_method: str = None
    pretrained_path: str = None
    unlearned_index: int = (
        None  # Set to None if pretrained experiment was unilogit-dataset
    )
    unlearned_round: int = None

    gpu_memory_utilization: float = 0.7
    num_gpus: int = 1

    lambd: float = 0.8
    steps: int = 1000

    seed: int = 0

    def to_dict(self):
        """Return the configuration as a dictionary."""
        return asdict(self)
