import argparse
import json
import re
import subprocess
from pathlib import Path
from ..dataset.human_eval import _get_human_eval_split
from ..config import Datasets

IMAGE = "humaneval-sandbox:latest"


def parse_step_number(file_name: str) -> int:
    """Extract step integer from step_000100.jsonl or similar."""
    match = re.search(r"step_(\d+)\.jsonl", file_name)
    if match:
        return int(match.group(1))
    return file_name


def parse_pass_at_k_from_text(text: str) -> dict:
    """Parse metrics from console log output."""
    metrics = {}

    # Matches patterns like:
    # 'pass@1': np.float64(0.6439)
    # 'pass@10': 0.7804
    pattern = r"['\"]?(pass@\d+)['\"]?\s*:\s*(?:np\.float\d+\()?([\d\.]+)\)?"

    matches = re.findall(pattern, text)
    for k, val in matches:
        metrics[k] = float(val)

    return metrics


def get_queries_range(sample_file_name):    
    query_ids = []

    with open(sample_file_name, "r") as f:
        for line in f:
            if not line.strip():
                continue

            data = json.loads(line)
            query_id = int(data["task_id"].split("/")[-1])
            query_ids.append(query_id)

    return min(query_ids), max(query_ids)


def evaluate_steps(humaneval_path: Path, query_ids):
    """Evaluate step_*.jsonl files and maintain cumulative pass@k results in JSON."""
    samples = sorted(
        [
            f
            for f in humaneval_path.glob("step_*.jsonl")
            if not f.name.endswith("_results.jsonl")
        ]
    )

    if not samples:
        raise SystemExit(f"No step_*.jsonl files found in {humaneval_path}")

    humaneval_path = humaneval_path.resolve()
    results_file = humaneval_path / "results.json"

    # Load existing results to avoid recalculating
    existing_results = []
    evaluated_steps = set()

    if results_file.exists():
        try:
            with results_file.open("r", encoding="utf-8") as f:
                existing_results = json.load(f)
                for res in existing_results:
                    # Only skip if pass@k data was successfully recorded
                    if "step" in res and any(k.startswith("pass@") for k in res):
                        evaluated_steps.add(res["step"])
            print(
                f"Loaded {len(evaluated_steps)} completed steps from {results_file.name}"
            )
        except Exception as e:
            print(
                f"Warning: Could not read existing {results_file.name}, starting fresh. Error: {e}"
            )

    results_map = {
        res["step"]: res
        for res in existing_results
        if res.get("step") in evaluated_steps
    }

    for sample_file in samples:
        step_val = parse_step_number(sample_file.name)

        if step_val in evaluated_steps:
            print(
                f"Skipping Step {step_val}: Metrics already calculated in {results_file.name}"
            )
            continue

        print()
        print("=" * 80)
        print(f"Evaluating {sample_file.name} (Step: {step_val})")
        print("=" * 80)
        
        command = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory=4g",
            "--cpus=4",
            "-v",
            f"{humaneval_path}:/samples:rw",
            IMAGE,
            "bash",
            "-c",
            (
                "python -c \""
                "import json; "
                "from human_eval.data import read_problems; "
                "problems = read_problems(); "
                f"subset = [problems[f'HumanEval/{{i}}'] for i in {query_ids}]; "
                "f = open('/tmp/problems_0_81.jsonl', 'w'); "
                "[f.write(json.dumps(p) + '\\n') for p in subset]; "
                "f.close();\" && "
                f"evaluate_functional_correctness "
                f"/samples/{sample_file.name} "
                f"--problem_file=/tmp/problems_0_81.jsonl "
                f'--k=\\"1,5,10\\"'
            ),
        ]

        print("$", " ".join(command))
        print()

        # Capture both stdout and stderr together
        res = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )

        output_text = res.stdout
        print(output_text)

        # 1. Try parsing pass@k from combined terminal output
        metrics = parse_pass_at_k_from_text(output_text)

        step_result = {"step": step_val}
        step_result.update(metrics)

        results_map[step_val] = step_result

        # Save updated list directly to host file
        sorted_results = [results_map[k] for k in sorted(results_map.keys())]
        with results_file.open("w", encoding="utf-8") as f:
            json.dump(sorted_results, f, indent=2)

        print(f"Saved metrics for step {step_val}: {metrics} -> {results_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate existing HumanEval JSONL samples on HumanEval problems 0-81."
    )

    parser.add_argument(
        "--experiment_path",
        type=Path,
        required=True,
        help="Path to the experiment directory.",
    )

    args = parser.parse_args()

    experiment_path = Path("experiments") / args.experiment_path

    if not experiment_path.is_dir():
        raise SystemExit(f"Experiment directory not found: {experiment_path}")

    humaneval_path = experiment_path / "humaneval"

    if not humaneval_path.is_dir():
        raise SystemExit(f"HumanEval directory not found: {humaneval_path}")
    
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

    evaluate_steps(humaneval_path=humaneval_path, query_ids=query_ids)


if __name__ == "__main__":
    main()
