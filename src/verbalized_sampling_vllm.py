import re
import json
import os

from vllm import LLM, SamplingParams

from .utils import save_responses, load_dataset
from .parser import load_config
from .model import load_tokenizer
from .utils import current_datatime, set_seed
from .config import Methods

VS_SYSTEM_PROMPT = """You are a helpful assistant.

For each query, generate exactly ten possible responses.

Each response must be enclosed in a <response> tag and contain exactly one
<text> tag and one <probability> tag.

The probability must be a decimal number strictly less than 0.10.

The output must contain exactly ten <response> blocks and nothing else.

Example format:

<response>
<text>[response text]</text>
<probability>0.0XX</probability>
</response>

<response>
<text>[response text]</text>
<probability>0.0XX</probability>
</response>

...

(repeat until there are exactly 10 <response> blocks)
"""


def parse_verbalized_sampling(text):
    pattern = re.compile(
        r"<response>\s*"
        r"<text>(.*?)</text>\s*"
        r"<probability>(.*?)</probability>\s*"
        r"</response>",
        re.DOTALL,
    )

    responses = []
    probabilities = []

    for match in pattern.finditer(text):
        response = match.group(1).strip()

        try:
            probability = float(match.group(2).strip())
        except ValueError:
            continue

        responses.append(response)
        probabilities.append(probability)

    return responses, probabilities


def main():
    set_seed(1)

    config = load_config()
    config.method = Methods.VERBALIZED
    sequence_max_tokens = (config.max_new_tokens + 20) * config.n_samples

    base_dir = f"experiments/{current_datatime()}"
    response_dir = os.path.join(base_dir, "responses")
    config_dir = os.path.join(base_dir, "config")

    os.makedirs(response_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)

    print(json.dumps(config.to_dict(), indent=4))

    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=4)

    print("Loading tokenizer...")
    tokenizer = load_tokenizer(config.model_name)

    print("Loading vLLM...")
    llm = LLM(
        model=config.model_name,
        trust_remote_code=True,
        gpu_memory_utilization=config.gpu_memory_utilization,
    )

    dataset = load_dataset(config.dataset)

    prompts = []

    for query in dataset:
        messages = [
            {
                "role": "system",
                "content": VS_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": query,
            },
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        prompts.append(prompt)

    sampling_params = SamplingParams(
        temperature=config.temperature_base,
        max_tokens=sequence_max_tokens,
    )

    print(f"Generating {len(prompts)} queries...")

    outputs = llm.generate(prompts, sampling_params)

    for query_id, output in enumerate(outputs):

        text = output.outputs[0].text

        responses, probabilities = parse_verbalized_sampling(text)

        if len(responses) != 10:
            print(
                f"Warning for query {query_id}: "
                f"expected 10 responses but received "
                f"{len(responses)}."
            )
            print("Output:")
            print(text)

        save_responses(
            responses=responses,
            query_id=query_id,
            global_step=0,
            response_dir=response_dir,
        )

    print("All experiments completed.")


if __name__ == "__main__":
    main()
