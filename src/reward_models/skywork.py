import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class SkyworkRewardModelNames:
    LLAMA_3_2_1B = "Skywork/Skywork-Reward-V2-Llama-3.2-1B"
    LLAMA_3_2_3B = "Skywork/Skywork-Reward-V2-Llama-3.2-3B"
    LLAMA_3_1_8B = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
    LLAMA_3_1_8B_40M = "Skywork/Skywork-Reward-V2-Llama-3.1-8B-40M"

    QWEN3_0_6B = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    QWEN3_1_7B = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
    QWEN3_4B = "Skywork/Skywork-Reward-V2-Qwen3-4B"
    QWEN3_8B = "Skywork/Skywork-Reward-V2-Qwen3-8B"

class SkyworkRewardModel:
    def __init__(
        self,
        model_name="Skywork/Skywork-Reward-V2-Qwen3-1.7B",
        device="cuda",
        max_length=16384,
    ):
        self.device = device
        self.max_length = max_length

        print(f"Loading reward model: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            num_labels=1,
        )

        self.model.eval()

        print("Reward model loaded.")

    @torch.no_grad()
    def get_reward(self, prompt, response):
        conversation = [
            {
                "role": "user",
                "content": prompt,
            },
            {
                "role": "assistant",
                "content": response,
            },
        ]

        formatted = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
        )

        # Remove BOS if the chat template adds it
        if (
            self.tokenizer.bos_token is not None
            and formatted.startswith(self.tokenizer.bos_token)
        ):
            formatted = formatted[len(self.tokenizer.bos_token):]

        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        reward = self.model(**inputs).logits[0][0].item()

        return reward