"""Draw the network diagrams and example predictions.

    python -m experiments.figures

The diagrams need only the settings. The predictions need the trained NumPy network for
MNIST, seed 0.
"""

import json
from pathlib import Path

import numpy as np

from experiments.run_single import DATASETS, IMPLEMENTATIONS, RESULTS_DIR, load_network_class, run_directory
from src.config import load_config

# Number of inputs and output units, and how to describe them.
ENDS = {
    "iris": (4, 3, "4 measurements", "3 species, softmax"),
    "breast_cancer": (30, 1, "30 measurements", "1 unit, sigmoid"),
    "mnist": (784, 10, "784 pixels", "10 digits, softmax"),
}
EXAMPLES = 10


def layer_sizes(dataset: str) -> list[int]:
    inputs, outputs, *_ = ENDS[dataset]
    return [inputs, *load_config(dataset).hidden_layers, outputs]


def most_confident_mistakes(labels: np.ndarray, probabilities: np.ndarray, count: int) -> np.ndarray:
    """Return the wrongly classified samples, the most confident first."""
    mistakes = np.flatnonzero(probabilities.argmax(axis=1) != labels)
    return mistakes[np.argsort(-probabilities[mistakes].max(axis=1), kind="stable")][:count]


def predict_test_digits(results_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the MNIST test images, their labels and the probabilities from the saved network."""
    from src.preprocessing.pipeline import prepare_dataset

    path = run_directory(results_dir, "mnist", "numpy", 0) / IMPLEMENTATIONS["numpy"][2]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Create it with: "
                                "python main.py train --dataset mnist --implementation numpy")
    test = prepare_dataset(load_config("mnist"), 0).test
    return test.features, test.labels, load_network_class("numpy").load(path).predict_proba(test.features)


def draw_predictions(results_dir: Path) -> Path:
    """Draw the first test digits, and the mistakes in which the network was most confident."""
    from src.visualization.predictions import plot_digits

    images, labels, probabilities = predict_test_digits(results_dir)
    accuracy = float((probabilities.argmax(axis=1) == labels).mean())
    record = run_directory(results_dir, "mnist", "numpy", 0) / "test.json"
    recorded = json.loads(record.read_text(encoding="utf-8"))["accuracy"]
    if not np.isclose(accuracy, recorded):
        raise ValueError(f"The saved network does not reach its recorded accuracy: {accuracy} instead of {recorded}")

    path = Path(results_dir) / "mnist" / "numpy" / "predictions.png"
    plot_digits(images, labels, probabilities, {
        f"The first {EXAMPLES} test images": np.arange(EXAMPLES),
        f"The {EXAMPLES} mistakes in which the network was most confident":
            most_confident_mistakes(labels, probabilities, EXAMPLES),
    }, path)
    return path


def main() -> None:
    from src.visualization.architecture import plot_architecture

    for dataset, title in DATASETS.items():
        path = RESULTS_DIR / "architecture" / f"{dataset}.png"
        plot_architecture(layer_sizes(dataset), title, *ENDS[dataset][2:], path)
    draw_predictions(RESULTS_DIR)


if __name__ == "__main__":
    main()
