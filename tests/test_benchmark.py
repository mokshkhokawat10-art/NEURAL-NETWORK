"""Measurements must describe the recorded training, and GPU results must stay separate."""

import json
import os
import platform
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from experiments import benchmark, compare
from experiments.compare import count_code_lines, load_gpu_runs, load_runs, summarize, update_tables
from experiments.data_loading import MINIMUM_SECONDS, measure_loading
from experiments.run_single import IMPLEMENTATIONS, run
from src.config import load_config
from src.evaluation.profiling import PeakMemory, current_memory, describe_machine, repeat_timing
from src.visualization.comparison import format_spread

HISTORY = {"train_loss": 0.1, "train_accuracy": 0.9, "validation_loss": 0.2, "validation_accuracy": 0.8}


def test_peak_memory_sees_a_short_allocation():
    before = current_memory()
    with PeakMemory() as memory:
        block = np.ones(25_000_000)  # 200 MB
        time.sleep(0.05)
        del block

    assert 195 < memory.peak - before < 260
    assert current_memory() - before < 60


def test_timing_repeats_until_the_minimum_time_is_reached():
    durations = repeat_timing(lambda: time.sleep(0.02), minimum_seconds=0.1)
    single = repeat_timing(lambda: time.sleep(0.02), minimum_seconds=0.0)

    assert 2 <= len(durations) <= 5 and sum(durations) >= 0.1
    assert len(single) == 1


def test_machine_description_names_the_hardware_but_not_the_user():
    machine = describe_machine()
    text = json.dumps(machine).lower()

    assert machine["logical_cores"] == os.cpu_count()
    assert machine["processor"] and machine["memory_gb"] > 0
    assert machine["libraries"]["torch"].startswith("2.")
    assert platform.node().lower() not in text
    assert os.path.expanduser("~").lower() not in text


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_benchmark_times_the_recorded_training_without_changing_it(monkeypatch, tmp_path, implementation):
    monkeypatch.setattr(benchmark, "MINIMUM_TRAINING_SECONDS", 0.0)
    monkeypatch.setattr(benchmark, "MINIMUM_INFERENCE_SECONDS", 0.01)
    monkeypatch.setattr(benchmark, "load_config", lambda dataset: replace(load_config(dataset), epochs=4))
    directory = run(replace(load_config("iris"), epochs=4), implementation, 0, tmp_path)
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    path = benchmark.benchmark_run("iris", implementation, 0, tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    training = record["training"]

    assert path == directory / "benchmark.json"
    assert {name: (directory / name).read_bytes() for name in before} == before
    assert record["device"] == "CPU"
    assert record["difference_from_recorded_run"] == 0
    assert training["total_seconds"] == pytest.approx(
        training["startup_seconds"] + 4 * training["epoch_seconds"])
    assert training["total_seconds"] > 0 and record["inference"]["seconds"] > 0
    assert 0 < record["memory_mb"]["after_import"] <= record["memory_mb"]["peak_training"]


def test_training_time_is_split_into_start_up_and_epochs():
    """With 2 s of start-up and 0.5 s per epoch, 10 epochs take 7 s and 1 epoch 2.5 s."""
    assert benchmark.split_training_time(7.0, 2.5, epochs=10) == pytest.approx((2.0, 0.5))


def write_records(results_dir):
    """Write made-up records for every configured CPU and GPU run. The loss is the seed."""
    for dataset in ("iris", "breast_cancer", "mnist"):
        for implementation in IMPLEMENTATIONS:
            for seed in load_config(dataset).seeds:
                value = float(seed)
                directory = results_dir / dataset / implementation / f"seed_{seed}"
                directory.mkdir(parents=True)
                scores = {"precision": 0.5, "recall": 0.5, "f1": 0.5}
                names = {"iris": 3, "breast_cancer": 2, "mnist": 10}[dataset]
                records = {
                    "run.json": {"final": HISTORY, "parameter_count": 7},
                    "test.json": {
                        "samples": 10, "loss": value, "accuracy": 0.5, **scores,
                        "per_class": {f"class {n}" if dataset != "breast_cancer" else
                                      ("malignant", "benign")[n]: scores for n in range(names)},
                        "confusion_matrix": np.eye(names, dtype=int).tolist()},
                    "benchmark.json": {
                        "device": "CPU", "threads": 4, "import_seconds": 1.0,
                        "training": {"total_seconds": value + 1, "startup_seconds": 0.5,
                                     "epoch_seconds": 0.1, "repeats": 1},
                        "inference": {"samples": 10, "seconds": 0.001, "repeats": 1},
                        "memory_mb": {"after_import": 50, "before_training": 60, "peak_training": 80},
                        "difference_from_recorded_run": 0.0},
                }
                for name, record in records.items():
                    (directory / name).write_text(json.dumps(record), encoding="utf-8")
        for seed in load_config(dataset).seeds:
            directory = results_dir / "gpu" / dataset / f"seed_{seed}"
            directory.mkdir(parents=True)
            on_gpu = records["benchmark.json"] | {
                "device": "Test GPU", "cuda": "1.0", "gpu_memory_mb": {"peak_tensors": 5.0},
                "training": {"total_seconds": 99.0, "startup_seconds": 0.5, "epoch_seconds": 0.2, "repeats": 1}}
            (directory / "benchmark.json").write_text(json.dumps(on_gpu), encoding="utf-8")
            loading = {"dataset": dataset, "seed": seed, "first_seconds": 0.5, "seconds": 0.25, "samples": 1000}
            path = results_dir / "comparison" / "data_loading" / f"{dataset}_seed_{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(loading), encoding="utf-8")
    machine = {
        "processor": "Test processor", "physical_cores": 2, "logical_cores": 4, "memory_gb": 8.0,
        "system": "Test 1", "python": "3", "libraries": {"numpy": "2"}, "threads_per_run": 4,
        "on_mains_power": True, "processor_load_before_percent": 1.0,
        "gpu": {"name": "Test GPU", "memory_mb": 4096, "driver": "1", "load_before_percent": 0}}
    for part in ("comparison", "gpu"):
        (results_dir / part / "machine.json").write_text(json.dumps(machine), encoding="utf-8")


def test_summary_is_the_mean_and_standard_deviation_over_the_seeds(tmp_path):
    write_records(tmp_path)
    summary = summarize(load_runs(tmp_path))
    iris, mnist = summary.loc[("iris", "keras")], summary.loc[("mnist", "keras")]

    assert summary.index[:4].tolist() == [("iris", name) for name in IMPLEMENTATIONS]
    assert iris["test_loss", "mean"] == pytest.approx(2.0)  # seeds 0 to 4
    assert iris["test_loss", "std"] == pytest.approx(np.std([0, 1, 2, 3, 4], ddof=1))
    assert mnist["total_seconds", "mean"] == pytest.approx(2.0)  # seeds 0 to 2, plus 1


def test_an_incomplete_comparison_is_refused(tmp_path):
    write_records(tmp_path)
    (tmp_path / "mnist" / "pytorch" / "seed_2" / "benchmark.json").unlink()

    with pytest.raises(FileNotFoundError, match=r"mnist.pytorch.seed_2.benchmark\.json"):
        load_runs(tmp_path)


def test_a_gpu_result_among_the_cpu_results_is_refused(tmp_path):
    write_records(tmp_path)
    path = tmp_path / "iris" / "pytorch" / "seed_1" / "benchmark.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"CPU"', '"NVIDIA GeForce RTX 2050"'), encoding="utf-8")

    with pytest.raises(ValueError, match="RTX 2050.*CPU comparison"):
        load_runs(tmp_path)


def test_compare_builds_everything_and_keeps_the_gpu_apart(monkeypatch, tmp_path):
    """The GPU times (99 s) may appear only in the parts about PyTorch on the GPU."""
    write_records(tmp_path / "results")
    pages = {name: tmp_path / f"{name}.md" for name in ("PAGE", "README")}
    for name, path in pages.items():
        monkeypatch.setattr(compare, name, path)
    for page, tables in compare.all_tables(tmp_path / "results").items():
        page.write_text("".join(f"<!-- generated: {name} -->\n<!-- end -->\n" for name in tables), encoding="utf-8")
        assert not any("99.000" in table for name, table in tables.items() if not name.startswith("gpu"))
    compare.compare(tmp_path / "results")
    figures = {path.relative_to(tmp_path / "results").as_posix() for path in (tmp_path / "results").rglob("*.png")}

    assert "99.000 ± 0.000 s" in pages["PAGE"].read_text(encoding="utf-8")
    assert "2.0 times slower" in pages["PAGE"].read_text(encoding="utf-8")  # 0.1 s against 0.2 s per epoch
    readme = pages["README"].read_text(encoding="utf-8")
    assert "99.0" not in readme
    assert readme.count("| 100.00 ± 0.00 ms | 200.00 ± 0.00 ms |") == 3  # an epoch on the CPU and the GPU
    assert figures == {"gpu/cpu_vs_gpu.png", *(f"comparison/{name}.png" for name in (
        "test_accuracy", "training_time", "inference_time", "memory", "dashboard",
        "confusion_iris", "confusion_breast_cancer", "confusion_mnist"))}


def test_networks_of_different_size_cannot_be_compared(tmp_path):
    write_records(tmp_path)
    path = tmp_path / "iris" / "keras" / "seed_0" / "run.json"
    path.write_text(json.dumps({"final": HISTORY, "parameter_count": 8}), encoding="utf-8")

    with pytest.raises(ValueError, match="iris differ in size"):
        compare.network_table(load_runs(tmp_path))


def test_data_loading_is_measured_for_the_whole_dataset(tmp_path):
    record = json.loads(measure_loading("breast_cancer", 0, tmp_path).read_text(encoding="utf-8"))

    assert record["samples"] == 569
    assert record["repeats"] > 1 and record["first_seconds"] > 0
    assert 0 < record["seconds"] < MINIMUM_SECONDS  # one repetition, not all of them together


def test_a_mean_and_its_deviation_are_shown_with_the_same_precision():
    assert format_spread(157.82, 0.354) == "158 ± 0"
    assert format_spread(18.72, 0.098) == "18.7 ± 0.1"
    assert format_spread(9.411, 0.184) == "9.41 ± 0.18"
    assert format_spread(0.0251, 0.0031) == "0.025 ± 0.003"


def test_generated_tables_replace_only_their_own_part_of_the_page(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("Before\n\n<!-- generated: speed -->\nold table\n<!-- end -->\n\nAfter\n", encoding="utf-8")
    update_tables(page, {"speed": "| new |"})
    update_tables(page, {"speed": "| new |"})

    assert page.read_text(encoding="utf-8") == (
        "Before\n\n<!-- generated: speed -->\n\n| new |\n\n<!-- end -->\n\nAfter\n")
    with pytest.raises(ValueError, match="memory"):
        update_tables(page, {"memory": "| x |"})


def test_only_real_code_lines_are_counted(tmp_path):
    path = tmp_path / "example.py"
    path.write_text('"""Module\ntext."""\n\n# comment\nx = 1  # note\n\ndef f():\n    """Text."""\n    return (\n        x\n    )\n',
                    encoding="utf-8")

    assert count_code_lines(path) == 5
