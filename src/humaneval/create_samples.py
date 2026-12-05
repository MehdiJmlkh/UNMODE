import argparse
import json
import re
from pathlib import Path
from ..config import Datasets
from ..dataset.human_eval import _get_human_eval_split


def normalize_completion(completion: str) -> str:
    completion = completion.strip("\n")

    lines = completion.splitlines()
    normalized = []

    for line in lines:
        if not line.strip():
            normalized.append("")
        elif line.startswith((" ", "\t")):
            normalized.append(line)
        else:
            normalized.append("    " + line)

    return "\n".join(normalized)


def parse_filename(path: Path):
    match = re.fullmatch(
        r"query_(\d+)_step_(\d+)\.json",
        path.name,
    )

    if not match:
        return None

    query_id = int(match.group(1))
    step = int(match.group(2))

    return query_id, step


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment_path",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    files_by_step = {}

    experiment_path = Path("experiments") / args.experiment_path
    response_dir = experiment_path / "responses"
    output_dir = experiment_path / "humaneval"
    
    config_dir = experiment_path / "config"
    config_path = config_dir / "config.json"
    with open(config_path, "r") as f:
        config = json.load(f)
       
        dataset, train_indices, test_indices = _get_human_eval_split()
       
        if config["dataset"] == Datasets.HUMAN_EVAL_TEST:
            query_ids = test_indices
        elif config["dataset"] == Datasets.HUMAN_EVAL_TRAIN:
            query_ids = train_indices
        else:
            query_ids = list(range(len(dataset)))
                
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in response_dir.glob("query_*_step_*.json"):
        parsed = parse_filename(path)

        if parsed is None:
            continue

        id, step = parsed
        
        query_id = query_ids[id]

        files_by_step.setdefault(step, []).append(
            (query_id, path)
        )

    if not files_by_step:
        raise SystemExit("No matching response files found.")


    for step, files in sorted(files_by_step.items()):
        files.sort(key=lambda x: x[0])

        output_path = output_dir / f"step_{step:06d}.jsonl"

        total = 0

        with output_path.open("w", encoding="utf-8") as out:
            for query_id, input_path in files:
                with input_path.open("r", encoding="utf-8") as f:
                    responses = json.load(f)

                if not isinstance(responses, list):
                    raise ValueError(
                        f"{input_path} does not contain a JSON list"
                    )

                for response in responses:
                    if not isinstance(response, str):
                        raise ValueError(
                            f"{input_path}: completion is not a string"
                        )

                    sample = {
                        "task_id": f"HumanEval/{query_id}",
                        "completion": normalize_completion(response),
                    }

                    out.write(
                        json.dumps(
                            sample,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    total += 1

        print(
            f"step {step:06d}: "
            f"{len(files)} problems, "
            f"{total} total completions -> {output_path}"
        )


if __name__ == "__main__":
    main()
