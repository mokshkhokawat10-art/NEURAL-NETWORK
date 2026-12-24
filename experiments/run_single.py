"""Train one implementation on one dataset with one seed, and record the result.

    python -m experiments.run_single iris numpy --seed 0

Libraries that load NumPy are imported inside the functions, because
configure_process() must limit the CPU threads before NumPy is first imported.
"""

import argparse
import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from src.config import ExperimentConfig, load_config
from src.runtime import configure_process

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Names used in titles and tables.
DATASETS = {"iris": "Iris", "breast_cancer": "Breast Cancer", "mnist": "MNIST"}
IMPLEMENTATION_NAMES = {
    "numpy": "NumPy", "tensorflow": "TensorFlow", "keras": "Keras", "pytorch": "PyTorch"}

# Module, class and model file of each implementation. Only the one in use is imported,
# so that the frameworks cannot influence each other's speed or memory.
IMPLEMENTATIONS = {
    "numpy": ("src.neural_network.model", "NeuralNetwork", "model.npz"),
    "tensorflow": ("src.tensorflow_keras.tensorflow_model", "TensorFlowNetwork", "model.ckpt"),
    "keras": ("src.tensorflow_keras.keras_model", "KerasNetwork", "model.keras"),
    "pytorch": ("src.pytorch.training", "PyTorchNetwork", "model.pt"),
}


def load_network_class(implementation: str) -> type:
    """Import and return the network class of one implementation."""
    if implementation not in IMPLEMENTATIONS:
        raise ValueError(f"Unknown implementation {implementation!r}. "
                         f"Expected one of: {', '.join(IMPLEMENTATIONS)}")
    module, class_name, _ = IMPLEMENTATIONS[implementation]
    return getattr(import_module(module), class_name)


def prepare_run(config: ExperimentConfig, seed: int):
    """Return the data, initial parameters and batch order that every implementation shares."""
    from src.neural_network.layers import initialize_parameters
    from src.preprocessing import pipeline

    data = pipeline.prepare_dataset(config, seed)
    sample_count, input_count = data.train.features.shape
    output_count = data.train.targets.shape[1]
    parameters = initialize_parameters([input_count, *config.hidden_layers, output_count], seed)
    batches = pipeline.make_batches(sample_count, config.batch_size, config.epochs, seed)
    return data, parameters, batches


def output_type(data) -> str:
    """Return the output that fits the targets: sigmoid for two classes, softmax for more."""
    return "sigmoid" if data.train.targets.shape[1] == 1 else "softmax"


def run_directory(results_dir: Path, dataset: str, implementation: str, seed: int) -> Path:
    return Path(results_dir) / dataset / implementation / f"seed_{seed}"


def train_model(config: ExperimentConfig, implementation: str, seed: int):
    """Return a trained model and its History. Only training and validation data are used."""
    network_class = load_network_class(implementation)
    data, parameters, batches = prepare_run(config, seed)
    model = network_class(parameters, output_type(data), config.learning_rate)
    return model, model.fit(data.train, data.validation, batches)


def run(config: ExperimentConfig, implementation: str, seed: int, results_dir: Path) -> Path:
    """Train once and save the history, a summary and the model. Returns their directory."""
    import pandas as pd

    model, history = train_model(config, implementation, seed)

    directory = run_directory(results_dir, config.dataset, implementation, seed)
    directory.mkdir(parents=True, exist_ok=True)
    epochs = pd.DataFrame(asdict(history))
    epochs.insert(0, "epoch", range(1, len(epochs) + 1))
    epochs.to_csv(directory / "history.csv", index=False)
    model.save(directory / IMPLEMENTATIONS[implementation][2])

    parameters = model.get_parameters()
    record = {
        "dataset": config.dataset,
        "implementation": implementation,
        "seed": seed,
        "settings": asdict(config),
        "layer_sizes": [parameters[0][0].shape[0], *(biases.size for _, biases in parameters)],
        "parameter_count": sum(weights.size + biases.size for weights, biases in parameters),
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
