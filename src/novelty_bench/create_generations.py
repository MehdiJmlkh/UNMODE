import argparse
import json
import re
from pathlib import Path

from ..utils import load_dataset

def create_noveltybench_generations(experiment_path, prompts):
    experiment_path = Path("experiments") / experiment_path

    responses_dir = experiment_path / "responses"
    generations_dir = experiment_path / "generations"
    generations_dir.mkdir(parents=True, exist_ok=True)

    pattern = re.compile(r"query_(\d+)_step_(\d+)\.json$")

    files_by_step = {}

    for file_path in responses_dir.glob("query_*_step_*.json"):
        match = pattern.match(file_path.name)

        if match is None:
            continue

        query_id = int(match.group(1))
        step = int(match.group(2))

        files_by_step.setdefault(step, []).append(
            (query_id, file_path)
        )

    for step, files in sorted(files_by_step.items()):
        round_dir = generations_dir / f"round_{step}"
        round_dir.mkdir(parents=True, exist_ok=True)

        output_file = round_dir / "generations.jsonl"

        written = 0
        skipped = 0

        with open(output_file, "w", encoding="utf-8") as f:
            for query_id, file_path in sorted(files):
                with open(file_path, "r", encoding="utf-8") as response_file:
                    responses = json.load(response_file)

                # Skip queries with empty responses
                if not responses:
                    print(f"Skipping query {query_id}: empty responses")
                    skipped += 1
                    continue

                item = {
                    "id": str(query_id),
                    "prompt": prompts[query_id],
                    "generations": responses,
                }

                f.write(
                    json.dumps(item, ensure_ascii=False) + "\n"
                )
                written += 1

        print(
            f"Created {output_file} "
            f"({written} queries, {skipped} skipped)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        required=True,
        help="Experiment path relative to the experiments directory",
    )
    args = parser.parse_args()

    config_path = Path("experiments") / args.path / "config" / "config.json"

    with open(config_path, "r") as f:
        config = json.load(f)

    dataset_name = config["dataset"]
    
    print("=" * 80)
    print("Dataset:", dataset_name)
    print("=" * 80)

    dataset = load_dataset(dataset_name)

    create_noveltybench_generations(
        args.path,
        dataset,
    )