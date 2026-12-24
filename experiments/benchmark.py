"""Measure time and memory of one training run in this process.

    python -m experiments.benchmark iris numpy --seed 0
    python -m experiments.benchmark iris pytorch --seed 0 --gpu

Repeats the recorded training without saving a model, and writes benchmark.json. GPU
results go to results/gpu/, never next to the CPU results.
"""

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from experiments.check_agreement import compare_histories
from experiments.run_single import (
    IMPLEMENTATIONS, RESULTS_DIR, load_network_class, output_type, prepare_run, run_directory)
from src.config import load_config
from src.runtime import configure_process

MINIMUM_TRAINING_SECONDS = 3.0
MINIMUM_INFERENCE_SECONDS = 1.0
INFERENCE_WARM_UP = 5


def benchmark_run(
    dataset: str, implementation: str, seed: int, results_dir: Path, gpu: bool = False
) -> Path:
    """Benchmark one configured run and return the path of the record."""
    from src.evaluation.profiling import PeakMemory, current_memory, repeat_timing

    start = time.perf_counter()
    network_class = load_network_class(implementation)
    import_seconds = time.perf_counter() - start
    memory = {"after_import": current_memory()}

    import pandas as pd

    config = load_config(dataset)
    data, parameters, batches = prepare_run(config, seed)
    options = {"device": "cuda"} if gpu else {}

    def train(epochs):
        """Train a new network. Building its graph, where there is one, is part of the time."""
        network = network_class(parameters, output_type(data), config.learning_rate, **options)
        start = time.perf_counter()
        history = network.fit(data.train, data.validation, batches[:epochs])
        return time.perf_counter() - start, network, history

    # The first training warms up the process and is not timed. It serves to measure
    # memory, and to check that the benchmark does the same work as the recorded run.
    memory["before_training"] = current_memory()
    with PeakMemory() as watched:
        _, network, history = train(config.epochs)
    memory["peak_training"] = watched.peak
    directory = run_directory(results_dir, dataset, implementation, seed)
    recorded = pd.read_csv(directory / "history.csv").drop(columns="epoch")
    difference = max(compare_histories(recorded, pd.DataFrame(asdict(history))).values())

    complete, first_epoch = [], []
    while not complete or sum(complete) + sum(first_epoch) < MINIMUM_TRAINING_SECONDS:
        complete.append(train(config.epochs)[0])
        first_epoch.append(train(1)[0])
    total, first = statistics.median(complete), statistics.median(first_epoch)
    startup, per_epoch = split_training_time(total, first, config.epochs)

    for _ in range(INFERENCE_WARM_UP):
        network.predict_proba(data.test.features)
    inference = repeat_timing(
        lambda: network.predict_proba(data.test.features), MINIMUM_INFERENCE_SECONDS)

    record = {
        "device": "CPU",
        "threads": config.threads,
        "import_seconds": import_seconds,
        "training": {
            "total_seconds": total,
            "startup_seconds": startup,
            "epoch_seconds": per_epoch,
            "repeats": len(complete),
        },
        "inference": {
            "samples": len(data.test.labels),
            "seconds": statistics.median(inference),
            "repeats": len(inference),
        },
        "memory_mb": memory,
        "difference_from_recorded_run": float(difference),
    }
    if gpu:
        record |= _describe_gpu()
        directory = Path(results_dir) / "gpu" / dataset / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
    path = directory / "benchmark.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def split_training_time(total: float, one_epoch: float, epochs: int) -> tuple[float, float]:
    """Split a complete training into its start-up and the time per epoch.

    A training of one epoch contains the same start-up, so the difference between the
    two is the time of the other epochs.
    """
    per_epoch = (total - one_epoch) / (epochs - 1)
    return total - epochs * per_epoch, per_epoch


def _describe_gpu() -> dict:
    """Return the GPU that was used and the highest memory PyTorch took on it."""
    import torch

    return {
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "gpu_memory_mb": {
            "peak_tensors": torch.cuda.max_memory_allocated() / 1e6,
            "peak_reserved": torch.cuda.max_memory_reserved() / 1e6,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("implementation", choices=IMPLEMENTATIONS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--gpu", action="store_true", help="only for pytorch")
    arguments = parser.parse_args()
    if arguments.gpu and arguments.implementation != "pytorch":
        parser.error("--gpu is only available for pytorch")

    configure_process(load_config(arguments.dataset).threads, use_gpu=arguments.gpu)
    benchmark_run(arguments.dataset, arguments.implementation, arguments.seed,
                  arguments.results_dir, arguments.gpu)


if __name__ == "__main__":
    main()
