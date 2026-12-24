"""Choose learning rate, batch size and epochs from validation results.

    python -m experiments.select_settings iris

The rule: train every candidate with every seed, average the validation loss over
the seeds and over neighboring epochs, and take the candidate and epoch where that
average is lowest. Validation loss jumps between epochs, so without the second
average the rule would pick a single lucky epoch. The test set is never used.

The result is a table in results/<dataset>/. The chosen values are then written into
config/<dataset>.toml by hand.
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from experiments.run_single import RESULTS_DIR, train_model
from src.config import ExperimentConfig, load_config
from src.runtime import configure_process

# For each dataset: learning rates, batch sizes, the longest training to consider, and
# the number of neighboring epochs to average.
CANDIDATES = {
    "iris": ((0.01, 0.03, 0.1, 0.3, 1.0), (8, 16, 32), 200, 21),
    "breast_cancer": ((0.01, 0.03, 0.1, 0.3, 1.0), (16, 32, 64), 200, 21),
    "mnist": ((0.05, 0.1, 0.2, 0.4), (64, 128), 25, 3),
}


def validation_curve(config: ExperimentConfig, seed: int) -> list[dict]:
    """Train once and return the validation results of every epoch."""
    _, history = train_model(config, "numpy", seed)
    return [
        {"learning_rate": config.learning_rate, "batch_size": config.batch_size, "seed": seed,
         "epoch": epoch, "validation_loss": loss, "validation_accuracy": accuracy}
        for epoch, (loss, accuracy) in enumerate(
            zip(history.validation_loss, history.validation_accuracy), start=1)
    ]


def choose_settings(curves, window: int):
    """Return one row per candidate at its best epoch, best candidate first.

    Takes a DataFrame of validation_curve() rows. All values are averages over the
    seeds and over `window` epochs centered on the best one, or fewer at either end.
    Settings whose loss becomes infinite or undefined for any seed are left out.
    """
    import numpy as np
    import pandas as pd

    rows = []
    for (learning_rate, batch_size), group in curves.groupby(["learning_rate", "batch_size"]):
        if not np.isfinite(group["validation_loss"]).all():
            continue
        by_seed = group.pivot(index="epoch", columns="seed")
        smooth = by_seed.rolling(window, center=True, min_periods=1).mean()
        mean_loss = smooth["validation_loss"].mean(axis=1)
        epoch = mean_loss.idxmin()
        rows.append({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epoch,
            "validation_loss_mean": mean_loss[epoch],
            "validation_loss_std": smooth["validation_loss"].loc[epoch].std(),
            "validation_accuracy_mean": smooth["validation_accuracy"].loc[epoch].mean(),
        })
    return pd.DataFrame(rows).sort_values("validation_loss_mean", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=CANDIDATES)
    dataset = parser.parse_args().dataset

    config = load_config(dataset)
    learning_rates, batch_sizes, epochs, window = CANDIDATES[dataset]
    candidates = [
        replace(config, learning_rate=rate, batch_size=size, epochs=epochs)
        for rate, size in itertools.product(learning_rates, batch_sizes)
    ]
    jobs = list(itertools.product(candidates, config.seeds))

    # Runs in parallel, leaving some processor capacity free for other programs.
    workers = max(1, (os.cpu_count() or 1) // config.threads - 1)
    with ProcessPoolExecutor(workers, initializer=configure_process,
                             initargs=(config.threads,)) as pool:
        curves = [row for rows in pool.map(validation_curve, *zip(*jobs)) for row in rows]

    import pandas as pd

    table = choose_settings(pd.DataFrame(curves), window)
    path = RESULTS_DIR / dataset / "settings_selection.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6g")
    print(f"{dataset}: {len(jobs)} runs of {epochs} epochs\n{table.to_string(float_format='%.4g')}")


if __name__ == "__main__":
    main()
