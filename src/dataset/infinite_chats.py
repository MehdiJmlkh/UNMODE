from datasets import load_dataset


def load_infinite_chats():
    infinite_chats = load_dataset(
        "liweijiang/infinite-chats-eval",
        split="train"
    )

    return infinite_chats["query"]


from datasets import load_dataset


def load_infinite_chats_taxonomy(seed=42, n=100):
    dataset = load_dataset("liweijiang/infinite-chats-taxonomy")["train"]

    dataset = dataset.shuffle(seed=seed).select(range(n))

    prompts = [
        next(
            message["content"]
            for message in messages
            if message["role"] == "user"
        )
        for messages in dataset["messages"]
    ]

    return prompts