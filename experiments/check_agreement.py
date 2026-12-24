"""Measure how closely another implementation follows the NumPy network.

    python -m experiments.check_agreement tensorflow
    python -m experiments.check_agreement nudged_numpy

Compares the runs recorded in results/ and writes results/agreement/<name>.csv.

nudged_numpy is the control. It trains the NumPy network again after changing its
initial weights by about 1e-7, the precision of a 32-bit number. The gap this
causes is what rounding alone can explain.
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from experiments.run_single import IMPLEMENTATIONS, RESULTS_DIR, load_network_class, prepare_run
from src.config import load_config
from src.runtime import configure_process

DATASETS = ("iris", "breast_cancer", "mnist")
CONTROL = "nudged_numpy"


def nudge(parameters: list) -> list:
    """Return the parameters with every weight changed by a random factor of 1 ± 1e-7."""
    import numpy as np

    generator = np.random.default_rng(0)
    return [
        ((weights * (1 + 1e-7 * generator.choice([-1, 1], weights.shape))).astype(weights.dtype), biases)
        for weights, biases in parameters
    ]


def compare_histories(reference, other) -> dict[str, float]:
    """Return the largest difference of any epoch: relative for losses, absolute for accuracy."""
    if len(reference) != len(other):
        raise ValueError(f"Cannot compare histories of {len(reference)} and {len(other)} epochs")
    difference = (other - reference).abs()
    return {
        "train_loss": (difference["train_loss"] / reference["train_loss"]).max(),
        "validation_loss": (difference["validation_loss"] / reference["validation_loss"]).max(),
        "accuracy": difference[["train_accuracy", "validation_accuracy"]].max().max(),
    }


def check_run(dataset: str, seed: int, compared: str, results_dir: Path) -> dict:
    """Compare one recorded NumPy run with the same run of another implementation.

    `gradients` compares both networks on the first batch, given equal parameters:
    once with the initial and once with the final ones. The larger value counts.
    """
    import numpy as np
    import pandas as pd

    from src.neural_network.backpropagation import gradient_error

    config = load_config(dataset)
    data, initial_parameters, batches = prepare_run(config, seed)
    output = "sigmoid" if data.train.targets.shape[1] == 1 else "softmax"
    is_control = compared == CONTROL
    numpy_class = load_network_class("numpy")
    compared_class = numpy_class if is_control else load_network_class(compared)

    def build(network_class, parameters):
        return network_class(parameters, output, config.learning_rate)

    def read(implementation):
        directory = Path(results_dir) / dataset / implementation / f"seed_{seed}"
        model = load_network_class(implementation).load(directory / IMPLEMENTATIONS[implementation][2])
        return model, pd.read_csv(directory / "history.csv").drop(columns="epoch")

    reference, reference_history = read("numpy")
    if is_control:
        model = build(numpy_class, nudge(initial_parameters))
        history = pd.DataFrame(asdict(model.fit(data.train, data.validation, batches)))
    else:
        model, history = read(compared)

    rows = batches[0][0]
    batch = data.train.features[rows], data.train.targets[rows]
    gradient_differences = []
    for parameters in (initial_parameters, reference.get_parameters()):
        expected = build(numpy_class, parameters).compute_gradients(*batch)[2]
        start = nudge(parameters) if is_control else parameters
        actual = build(compared_class, start).compute_gradients(*batch)[2]
        gradient_differences += [
            gradient_error(a, np.asarray(b)) for a, b in zip(expected, actual, strict=True)]

    pairs = zip(reference.get_parameters(), model.get_parameters(), strict=True)
    return {
        "dataset": dataset,
        "seed": seed,
        "gradients": max(gradient_differences),
        **compare_histories(reference_history, history),
        "final_parameters": max(gradient_error(a, b) for pair in pairs for a, b in zip(*pair)),
    }


def main() -> None:
    choices = [name for name in IMPLEMENTATIONS if name != "numpy"] + [CONTROL]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("compared", choices=choices)
    compared = parser.parse_args().compared

    jobs = [(name, seed) for name in DATASETS for seed in load_config(name).seeds]
    threads = load_config(DATASETS[0]).threads
    workers = max(1, (os.cpu_count() or 1) // threads - 1)
    with ProcessPoolExecutor(workers, initializer=configure_process, initargs=(threads,)) as pool:
        rows = list(pool.map(
            check_run, *zip(*jobs), itertools.repeat(compared), itertools.repeat(RESULTS_DIR)))

    import pandas as pd

    table = pd.DataFrame(rows)
    path = RESULTS_DIR / "agreement" / f"{compared}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.3g")
    largest = table.drop(columns="seed").groupby("dataset", sort=False).max()
    print(f"NumPy against {compared}: largest difference over all seeds\n"
          f"{largest.to_string(float_format='%.1e')}")


if __name__ == "__main__":
    main()
