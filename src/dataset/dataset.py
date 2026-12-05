import torch
from torch.utils.data import Dataset
from datasets import load_dataset
import random


class ForgetDataset(Dataset):

    def __init__(
        self,
        prompts,
        answers,
        tokenizer,
        max_length=512,
    ):

        assert len(prompts) == len(answers)

        self.examples = []

        for prompt, answer in zip(prompts, answers):

            self.examples.append(
                self.build_example(
                    prompt,
                    answer,
                    tokenizer,
                    max_length,
                )
            )

    def build_example(
        self,
        prompt,
        answer,
        tokenizer,
        max_length,
    ):

        # Prompt only
        prompt_text = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

        # Prompt + assistant answer
        full_text = prompt_text + answer + tokenizer.eos_token

        full = tokenizer(
            full_text,
            add_special_tokens=False,
        )

        prompt_tokens = tokenizer(
            prompt_text,
            truncation=True,
            max_length=max_length,
        )

        labels = full["input_ids"].copy()

        prompt_len = len(prompt_tokens["input_ids"])

        # Ignore prompt tokens
        labels[:prompt_len] = [-100] * prompt_len

        return {
            "input_ids": torch.tensor(full["input_ids"]),
            "attention_mask": torch.tensor(full["attention_mask"]),
            "labels": torch.tensor(labels),
        }

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class RetainDataset(Dataset):

    def __init__(
        self,
        tokenizer,
        max_samples=5000,
        max_length=512,
    ):

        self.examples = []
        self.tokenizer = tokenizer

        sources = [
            {
                "name": "ultrachat",
                "weight": 0.45,
                "dataset": "HuggingFaceH4/ultrachat_200k",
                "config": "default",
                "split": "train_sft",
            },
            # {
            #     "name": "tulu",
            #     "weight": 0.20,
            #     "dataset": "allenai/tulu-3-sft-mixture",
            #     "split": "train",
            # },
            # {
            #     "name": "gsm8k",
            #     "weight": 0.15,
            #     "dataset": "openai/gsm8k",
            #     "config": "main",
            #     "split": "train",
            # },
            # {
            #     "name": "codealpaca",
            #     "weight": 0.10,
            #     "dataset": "sahil2801/CodeAlpaca-20k",
            #     "split": "train",
            # },
            # {
            #     "name": "wikipedia",
            #     "weight": 0.10,
            #     "dataset": "wikimedia/wikipedia",
            #     "config": "20231101.en",
            #     "split": "train",
            # },
        ]

        for source in sources:

            num_samples = int(max_samples * source["weight"])

            ds = load_dataset(
                source["dataset"],
                source.get("config"),
                split=source["split"],
            )

            ds = ds.shuffle(seed=42)

            ds = ds.select(
                range(min(num_samples, len(ds)))
            )

            for row in ds:

                formatted = self.format_example(
                    source["name"],
                    row,
                )

                if formatted is None:
                    continue
                
                messages, answer = formatted

                self.examples.append(
                    self.build_example(
                        messages,
                        answer,
                        tokenizer,
                        max_length,
                    )
                )

        random.shuffle(self.examples)


    def format_example(
        self,
        name,
        row,
    ):

        ###########################################
        # UltraChat
        ###########################################

        if name == "ultrachat":

            messages = row["messages"]

            if (
                len(messages) < 2
                or messages[-1]["role"] != "assistant"
            ):
                return None

            return (
                messages[:-1],
                messages[-1]["content"],
            )

        ###########################################
        # Tulu
        ###########################################

        elif name == "tulu":

            messages = row["messages"]

            if (
                len(messages) < 2
                or messages[-1]["role"] != "assistant"
            ):
                return None

            return (
                messages[:-1],
                messages[-1]["content"],
            )

        ###########################################
        # GSM8K
        ###########################################

        elif name == "gsm8k":

            return (
                [
                    {
                        "role": "user",
                        "content": row["question"],
                    }
                ],
                row["answer"],
            )

        ###########################################
        # Code Alpaca
        ###########################################

        elif name == "codealpaca":

            instruction = row["instruction"]
            inp = row.get("input", "")

            if inp:
                prompt = instruction + "\n\n" + inp
            else:
                prompt = instruction

            return (
                [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                row["output"],
            )

        ###########################################
        # Wikipedia
        ###########################################

        elif name == "wikipedia":

            text = row["text"].strip()

            tokens = self.tokenizer.encode(
                text,
                add_special_tokens=False,
            )

            if len(tokens) < 256:
                return None

            split = min(
                256,
                len(tokens) // 2,
            )

            prompt = self.tokenizer.decode(
                tokens[:split],
                skip_special_tokens=True,
            )

            answer = self.tokenizer.decode(
                tokens[split:],
                skip_special_tokens=True,
            )

            return (
                [
                    {
                        "role": "user",
                        "content":
                            "Continue the following text:\n\n"
                            + prompt,
                    }
                ],
                answer,
            )

        raise ValueError(name)

    def build_example(
        self,
        messages,
        answer,
        tokenizer,
        max_length,
    ):

        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=False,
        )["input_ids"]

        answer_ids = tokenizer(
            answer,
            add_special_tokens=False,
        )["input_ids"]

        eos = [tokenizer.eos_token_id]

        ####################################################################
        # Keep the assistant answer whenever possible.
        # If necessary, truncate the prompt from the left.
        ####################################################################

        total_len = len(prompt_ids) + len(answer_ids) + 1

        if total_len > max_length:

            overflow = total_len - max_length

            if overflow < len(prompt_ids):
                prompt_ids = prompt_ids[overflow:]
            else:
                # Prompt is completely removed.
                prompt_ids = []

                overflow -= len(prompt_ids)

                if overflow > 0:
                    answer_ids = answer_ids[overflow:]

        input_ids = prompt_ids + answer_ids + eos

        attention_mask = [1] * len(input_ids)

        labels = (
            [-100] * len(prompt_ids)
            + answer_ids
            + eos
        )

        assert len(input_ids) == len(labels)
        assert len(input_ids) == len(attention_mask)
        assert len(input_ids) <= max_length

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                attention_mask,
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
        }

    def __len__(self):
        return len(self.examples)


    def __getitem__(self, idx):
        return self.examples[idx]


class DataCollator:

    def __init__(self, tokenizer):

        self.tokenizer = tokenizer

    def __call__(self, batch):

        input_ids = torch.nn.utils.rnn.pad_sequence(
            [x["input_ids"] for x in batch],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )

        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [x["attention_mask"] for x in batch],
            batch_first=True,
            padding_value=0,
        )

        labels = torch.nn.utils.rnn.pad_sequence(
            [x["labels"] for x in batch],
            batch_first=True,
            padding_value=-100,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
