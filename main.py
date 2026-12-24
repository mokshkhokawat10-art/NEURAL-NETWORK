"""Command line entry point.

    python main.py train --dataset iris --implementation numpy
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from experiments.run_single import IMPLEMENTATIONS, RESULTS_DIR
from src.config import load_config
from src.visualization.curves import plot_learning_curves

PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS = {"iris": "Iris", "breast_cancer": "Breast Cancer", "mnist": "MNIST"}
IMPLEMENTATION_NAMES = {
    "numpy": "NumPy", "tensorflow": "TensorFlow", "keras": "Keras", "pytorch": "PyTorch"}


def train(dataset: str, implementation: str, results_dir: Path) -> None:
    """Train with every configured seed, each in a fresh process, and draw the learning curves."""
    directory = results_dir / dataset / implementation
    histories = []
    for seed in load_config(dataset).seeds:
        subprocess.run(
            [sys.executable, "-m", "experiments.run_single", dataset, implementation,
             "--seed", str(seed), "--results-dir", str(results_dir.resolve())],
            cwd=PROJECT_ROOT, check=True,
        )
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the neural networks of this project.")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help=train.__doc__.strip())
    train_parser.add_argument("--dataset", choices=DATASETS, required=True)
    train_parser.add_argument("--implementation", choices=IMPLEMENTATIONS, required=True)
    train_parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    arguments = parser.parse_args()

    train(arguments.dataset, arguments.implementation, arguments.results_dir)


if __name__ == "__main__":
    main()
