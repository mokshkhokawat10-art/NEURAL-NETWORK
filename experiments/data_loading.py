"""Measure how long it takes to load and prepare one dataset.

    python -m experiments.data_loading iris --seed 0

The same code prepares the data for all four implementations, so this is measured per
dataset and seed, not per implementation. The first time in a process also loads parts of
scikit-learn and pandas, so it is recorded apart from the repetitions.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from experiments.run_single import RESULTS_DIR
from src.config import load_config
from src.runtime import configure_process

MINIMUM_SECONDS = 1.0


def measure_loading(dataset: str, seed: int, results_dir: Path) -> Path:
    """Time the preparation of a dataset and return the path of the record."""
    from src.evaluation.profiling import repeat_timing
    from src.preprocessing import pipeline

    config = load_config(dataset)
    start = time.perf_counter()
    data = pipeline.prepare_dataset(config, seed)
    first_seconds = time.perf_counter() - start
    durations = repeat_timing(lambda: pipeline.prepare_dataset(config, seed), MINIMUM_SECONDS)

    splits = (data.train, data.validation, data.test)
    record = {
        "dataset": dataset,
        "seed": seed,
        "first_seconds": first_seconds,
        "seconds": statistics.median(durations),
        "repeats": len(durations),
        "samples": sum(len(split.labels) for split in splits),
        "memory_mb": sum(array.nbytes for split in splits
                         for array in (split.features, split.targets, split.labels)) / 1e6,
    }
    path = Path(results_dir) / "comparison" / "data_loading" / f"{dataset}_seed_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    arguments = parser.parse_args()

    configure_process(load_config(arguments.dataset).threads)
    measure_loading(arguments.dataset, arguments.seed, arguments.results_dir)


if __name__ == "__main__":
    main()
