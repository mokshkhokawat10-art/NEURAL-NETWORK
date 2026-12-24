"""Score one trained network on the test set.

    python -m experiments.evaluate iris numpy --seed 0

Reads the saved model and writes test.json next to it. Nothing is trained or changed.
"""

import argparse
import json
import math
from pathlib import Path

from experiments.run_single import (
    IMPLEMENTATIONS, RESULTS_DIR, load_network_class, run_directory)
from src.config import load_config
from src.runtime import configure_process


def evaluate_run(dataset: str, implementation: str, seed: int, results_dir: Path) -> Path:
    """Evaluate a saved network and return the path of the record."""
    from src.evaluation.metrics import classification_metrics, predict_classes
    from src.preprocessing import pipeline

    directory = run_directory(results_dir, dataset, implementation, seed)
    if not (directory / "run.json").is_file():
        raise FileNotFoundError(
            f"No trained model in {directory}. Create it with: "
            f"python main.py train --dataset {dataset} --implementation {implementation}")
    network = load_network_class(implementation).load(directory / IMPLEMENTATIONS[implementation][2])
    data = pipeline.prepare_dataset(load_config(dataset), seed)

    # Before the test set is used: is this really the model that was recorded?
    recorded = json.loads((directory / "run.json").read_text(encoding="utf-8"))["final"]
    validation_loss, _ = network.evaluate(data.validation)
    if not math.isclose(validation_loss, recorded["validation_loss"], rel_tol=1e-5):
        raise ValueError(
            f"The saved model of {dataset}, {implementation}, seed {seed} does not reproduce its "
            f"recorded validation loss: {validation_loss} instead of {recorded['validation_loss']}")

    loss, _ = network.evaluate(data.test)
    predicted = predict_classes(network.predict_proba(data.test.features))
    record = {
        "samples": len(data.test.labels),
        "loss": loss,
        **classification_metrics(data.test.labels, predicted, data.class_names),
    }
    path = directory / "test.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("implementation", choices=IMPLEMENTATIONS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    arguments = parser.parse_args()

    configure_process(load_config(arguments.dataset).threads)
    evaluate_run(arguments.dataset, arguments.implementation, arguments.seed, arguments.results_dir)


if __name__ == "__main__":
    main()
