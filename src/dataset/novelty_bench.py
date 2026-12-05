from datasets import load_dataset


def load_novelty_bench():
    dataset = load_dataset("yimingzhang/novelty-bench")

    return dataset["curated"]["prompt"]


def load_novelty_bench_wildchat(seed=42):
    dataset = load_dataset("yimingzhang/novelty-bench")

    wildchat = dataset["wildchat"]

    wildchat = wildchat.shuffle(seed=seed).select(range(100))

    return wildchat["prompt"]