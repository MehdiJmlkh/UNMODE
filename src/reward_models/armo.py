import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class ArmoRewardModel:
    MODEL_NAME = "RLHFlow/ArmoRM-Llama3-8B-v0.1"

    def __init__(
        self,
        model_name=MODEL_NAME,
        device_map="auto",
        max_length=8192,
    ):
        self.model_name = model_name
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=True,
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        self.model.eval()

        # With device_map="auto", get the device from the model
        self.device = self.model.device

    @torch.no_grad()
    def get_reward(self, prompt, response):
        messages = [
            {
                "role": "user",
                "content": prompt,
            },
            {
                "role": "assistant",
                "content": response,
            },
        ]

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        output = self.model(input_ids)
        return output.score.float().item()