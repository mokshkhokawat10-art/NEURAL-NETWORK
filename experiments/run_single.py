"""Train one implementation on one dataset with one seed, and record the result.

    python -m experiments.run_single iris numpy --seed 0

Libraries that load NumPy are imported inside the functions, because
configure_process() must limit the CPU threads before NumPy is first imported.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.config import ExperimentConfig, load_config
from src.runtime import configure_process

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
IMPLEMENTATIONS = ("numpy",)


def train_model(config: ExperimentConfig, implementation: str, seed: int):
    """Return a trained model and its History.

    Every implementation gets the same data, initial parameters and batch order
    for a given seed. Only training and validation data are passed on.
    """
    from src.neural_network.layers import initialize_parameters
    from src.neural_network.model import NeuralNetwork
    from src.preprocessing import pipeline

    if implementation not in IMPLEMENTATIONS:
        raise ValueError(f"Unknown implementation {implementation!r}. "
                         f"Expected one of: {', '.join(IMPLEMENTATIONS)}")

    data = pipeline.prepare_dataset(config, seed)
    sample_count, input_count = data.train.features.shape
    output_count = data.train.targets.shape[1]

    model = NeuralNetwork(
        initialize_parameters([input_count, *config.hidden_layers, output_count], seed),
        output="sigmoid" if output_count == 1 else "softmax",
        learning_rate=config.learning_rate,
    )
    batches = pipeline.make_batches(sample_count, config.batch_size, config.epochs, seed)
    return model, model.fit(data.train, data.validation, batches)


def run(config: ExperimentConfig, implementation: str, seed: int, results_dir: Path) -> Path:
    """Train once and save the history, a summary and the model. Returns their directory."""
    import pandas as pd

    model, history = train_model(config, implementation, seed)

    directory = Path(results_dir) / config.dataset / implementation / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    epochs = pd.DataFrame(asdict(history))
    epochs.insert(0, "epoch", range(1, len(epochs) + 1))
    epochs.to_csv(directory / "history.csv", index=False)
    model.save(directory / "model.npz")

    weights = [layer.weights for layer in model.layers[::2]]
    record = {
        "dataset": config.dataset,
        "implementation": implementation,
        "seed": seed,
        "settings": asdict(config),
        "layer_sizes": [weights[0].shape[0], *(array.shape[1] for array in weights)],
        "parameter_count": sum(array.size + array.shape[1] for array in weights),
        "final": {name: values[-1] for name, values in asdict(history).items()},
    }
    (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("implementation", choices=IMPLEMENTATIONS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    arguments = parser.parse_args()

    config = load_config(arguments.dataset)
    configure_process(config.threads)
    run(config, arguments.implementation, arguments.seed, arguments.results_dir)


if __name__ == "__main__":
    main()
