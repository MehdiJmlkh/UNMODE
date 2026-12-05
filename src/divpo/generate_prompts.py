import json
from dataset.infinite_chats import load_infinite_chats, load_infinite_chats_taxonomy
from dataset.novelty_bench import load_novelty_bench


def save_prompts_jsonl(prompts, output_path="prompts.jsonl"):
    """
    Save a list of prompts in the format expected by generate_pairs.py.

    Args:
        prompts: list[str]
        output_path: path to the output .jsonl file
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for prompt in prompts:
            f.write(
                json.dumps(
                    {"prompt": prompt},
                    ensure_ascii=False,
                )
                + "\n"
            )
            
if __name__ == "__main__":
    save_prompts_jsonl(load_infinite_chats_taxonomy(n=5000), "infinite_chats_5k.jsonl")
