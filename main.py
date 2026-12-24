"""Command line entry point.

    python main.py train --dataset iris --implementation numpy
    python main.py evaluate
    python main.py benchmark cpu
    python main.py benchmark data
    python main.py benchmark gpu
    python main.py compare

Every training, evaluation and benchmark run gets a fresh process.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from experiments.compare import compare
from experiments.run_single import DATASETS, IMPLEMENTATION_NAMES, IMPLEMENTATIONS, RESULTS_DIR
from src.config import load_config
from src.evaluation.profiling import describe_gpu, describe_machine
from src.visualization.curves import plot_learning_curves

PROJECT_ROOT = Path(__file__).resolve().parent


def run_fresh(module: str, *arguments: str, seed: int, results_dir: Path) -> None:
    """Run one experiment module in its own process and stop if it fails."""
    subprocess.run(
        [sys.executable, "-m", module, *arguments, "--seed", str(seed),
         "--results-dir", str(results_dir.resolve())],
        cwd=PROJECT_ROOT, check=True,
    )


def train(dataset: str, implementation: str, results_dir: Path) -> None:
    """Train with every configured seed, each in a fresh process, and draw the learning curves."""
    directory = results_dir / dataset / implementation
    histories = []
    for seed in load_config(dataset).seeds:
        run_fresh("experiments.run_single", dataset, implementation, seed=seed, results_dir=results_dir)
        histories.append(pd.read_csv(directory / f"seed_{seed}" / "history.csv").assign(seed=seed))

    histories = pd.concat(histories)
    title = f"{DATASETS[dataset]}, {IMPLEMENTATION_NAMES[implementation]}"
    plot_learning_curves(histories, title, directory / "learning_curves.png")

    final = histories[histories["epoch"] == histories["epoch"].max()]
    print(f"{title}: {len(final)} seeds, {final['epoch'].iloc[0]} epochs, mean and standard deviation")
    for label, column, form in (
        ("Training loss", "train_loss", "{:.4f}"), ("Validation loss", "validation_loss", "{:.4f}"),
        ("Training accuracy", "train_accuracy", "{:.2%}"),
        ("Validation accuracy", "validation_accuracy", "{:.2%}"),
    ):
        print(f"  {label:<20}{form.format(final[column].mean())} ± {form.format(final[column].std())}")


def evaluate(results_dir: Path) -> None:
    """Score every trained network on the test set. Nothing is timed, so some run in parallel."""
    jobs = [(dataset, implementation, seed) for dataset in DATASETS
            for implementation in IMPLEMENTATIONS for seed in load_config(dataset).seeds]
    workers = max(1, (os.cpu_count() or 1) // load_config("iris").threads - 1)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run_fresh(
            "experiments.evaluate", *job[:2], seed=job[2], results_dir=results_dir), jobs))
    print(f"Evaluated {len(jobs)} networks")


def benchmark(results_dir: Path, gpu: bool) -> None:
    """Measure time and memory of every configured run, one after another."""
    output = results_dir / ("gpu" if gpu else "comparison")
    output.mkdir(parents=True, exist_ok=True)
    machine = describe_machine() | {"threads_per_run": load_config("iris").threads}
    if gpu:
        machine["gpu"] = describe_gpu()
    (output / "machine.json").write_text(json.dumps(machine, indent=2) + "\n", encoding="utf-8")

    names = ["pytorch"] if gpu else list(IMPLEMENTATIONS)
    options = ["--gpu"] if gpu else []
    jobs = [(dataset, seed) for dataset in DATASETS for seed in load_config(dataset).seeds]
    # Loading a framework is slower the first time, until its files are in memory. These
    # runs only warm up; the loop below replaces their records.
    for name in names:
        run_fresh("experiments.benchmark", jobs[0][0], name, *options, seed=jobs[0][1], results_dir=results_dir)

    for turn, (dataset, seed) in enumerate(jobs):
        first = turn % len(names)  # everyone gets to go first, in case the machine slows down
        for name in names[first:] + names[:first]:
            run_fresh("experiments.benchmark", dataset, name, *options, seed=seed, results_dir=results_dir)
        print(f"{turn + 1} of {len(jobs)}: {DATASETS[dataset]}, seed {seed}", flush=True)


def benchmark_data_loading(results_dir: Path) -> None:
    """Measure how long each dataset takes to load. All implementations share this code."""
    jobs = [(dataset, seed) for dataset in DATASETS for seed in load_config(dataset).seeds]
    warm_up = [(dataset, load_config(dataset).seeds[0]) for dataset in DATASETS]  # replaced below
    for dataset, seed in warm_up + jobs:
        run_fresh("experiments.data_loading", dataset, seed=seed, results_dir=results_dir)
    print(f"Measured {len(jobs)} runs")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate and compare the networks.")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help=train.__doc__.strip())
    train_parser.add_argument("--dataset", choices=DATASETS, required=True)
    train_parser.add_argument("--implementation", choices=IMPLEMENTATIONS, required=True)
    train_parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    commands.add_parser("evaluate", help="Score every trained network on the test set.")
    benchmark_parser = commands.add_parser("benchmark", help="Measure time and memory.")
    benchmark_parser.add_argument(
        "part", choices=("cpu", "data", "gpu"),
        help="cpu: all implementations. data: loading the datasets. gpu: PyTorch on the GPU")
    commands.add_parser("compare", help="Rebuild the comparison tables and figures.")
    arguments = parser.parse_args()

    if arguments.command == "train":
        train(arguments.dataset, arguments.implementation, arguments.results_dir)
    elif arguments.command == "evaluate":
        evaluate(RESULTS_DIR)
    elif arguments.command == "benchmark" and arguments.part == "data":
        benchmark_data_loading(RESULTS_DIR)
    elif arguments.command == "benchmark":
        benchmark(RESULTS_DIR, gpu=arguments.part == "gpu")
    else:
        compare()


if __name__ == "__main__":
    main()
