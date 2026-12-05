from pathlib import Path
import re
import subprocess
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "experiment_paths",
    nargs="+",
    help="Experiment IDs to process",
)
args = parser.parse_args()


for experiment_path in args.experiment_paths:
    command = [
        "env", "PYTHONPATH=src",
        "python3", "-m", "src.novelty_bench.create_generations",
        "--path", experiment_path
    ]
    subprocess.run(command, check=True)

    generations_dir = Path(f"experiments/{experiment_path}/generations")

    round_numbers = [
        int(match.group(1))
        for folder in generations_dir.iterdir()
        if folder.is_dir()
        and (match := re.fullmatch(r"round_(\d+)", folder.name))
    ]

    if not round_numbers:
        print(f"No rounds found for {experiment_path}")
        continue

    begin_round = min(round_numbers)
    end_round = max(round_numbers) + 1

    print(
        f"{experiment_path}: "
        f"rounds {begin_round} to {end_round - 1}"
    )

    for i in range(begin_round, end_round):
        eval_dir = f"experiments/{experiment_path}/generations/round_{i}"

        commands = [
            [
                "python3", "src/novelty_bench/partition.py",
                "--eval-dir", eval_dir,
                "--alg", "classifier"
            ],
            [
                "python3", "src/novelty_bench/score.py",
                "--eval-dir", eval_dir,
                "--patience", "0.8"
            ],
            [
                "python3", "src/novelty_bench/summarize.py",
                "--eval-dir", eval_dir
            ],
        ]

        print(f"\n===== Round {i} =====")

        for command in commands:
            print(f"$ {' '.join(command)}")
            subprocess.run(command, check=True)