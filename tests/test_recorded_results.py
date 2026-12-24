"""The committed results must be complete, unaltered and consistent with the published tables."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.compare import all_tables, load_gpu_runs, load_runs, pair_devices, summarize
from experiments.run_single import DATASETS, IMPLEMENTATIONS, RESULTS_DIR, run_directory
from src.config import load_config

RUNS = [(dataset, implementation, seed) for dataset in DATASETS
        for implementation in IMPLEMENTATIONS for seed in load_config(dataset).seeds]


def read(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def test_every_run_used_the_settings_in_the_config_files():
    for dataset, implementation, seed in RUNS:
        record = read(run_directory(RESULTS_DIR, dataset, implementation, seed), "run.json")
        expected = json.loads(json.dumps(load_config(dataset).__dict__))
        assert record["settings"] == expected, (dataset, implementation, seed)


def test_scores_follow_from_the_recorded_confusion_matrices():
    test_sizes = {"iris": 30, "breast_cancer": 114, "mnist": 10_000}
    for dataset, implementation, seed in RUNS:
        record = read(run_directory(RESULTS_DIR, dataset, implementation, seed), "test.json")
        matrix = np.array(record["confusion_matrix"])
        assert matrix.sum() == record["samples"] == test_sizes[dataset]
        assert record["accuracy"] == pytest.approx(matrix.trace() / matrix.sum())
        assert record["recall"] == pytest.approx(np.mean(matrix.diagonal() / matrix.sum(axis=1)))


def test_the_history_ends_with_the_recorded_final_values():
    for dataset, implementation, seed in RUNS:
        directory = run_directory(RESULTS_DIR, dataset, implementation, seed)
        history = pd.read_csv(directory / "history.csv")
        assert len(history) == load_config(dataset).epochs
        assert history.iloc[-1].drop("epoch").to_dict() == pytest.approx(read(directory, "run.json")["final"])


def test_the_benchmark_repeated_the_recorded_training_exactly():
    assert (load_runs(RESULTS_DIR)["difference"] == 0).all()


def test_gpu_records_come_from_a_gpu():
    assert load_gpu_runs(RESULTS_DIR)["device"].str.contains("NVIDIA").all()


def test_published_tables_match_the_records():
    for page, tables in all_tables(RESULTS_DIR).items():
        text = page.read_text(encoding="utf-8")
        for name, table in tables.items():
            assert f"<!-- generated: {name} -->\n\n{table}\n\n<!-- end -->" in text, (page.name, name)


def test_statements_about_accuracy_hold():
    """Checks the text of comparison.md and the README, as do the next tests."""
    def matrices(dataset, implementation):
        return [read(run_directory(RESULTS_DIR, dataset, implementation, seed), "test.json")["confusion_matrix"]
                for seed in load_config(dataset).seeds]

    for dataset in ("iris", "breast_cancer"):
        assert all(matrices(dataset, name) == matrices(dataset, "numpy") for name in IMPLEMENTATIONS)
    mnist = summarize(load_runs(RESULTS_DIR)).loc["mnist"]["test_accuracy"]
    assert mnist["mean"].max() - mnist["mean"].min() < 0.00041 < mnist["std"].min()

    iris = np.array(matrices("iris", "numpy"))
    assert iris.sum(axis=0).tolist() == [[50, 0, 0], [0, 50, 0], [0, 4, 46]] and iris[:, 2, 1].max() == 1
    cancer = np.array(matrices("breast_cancer", "numpy"))
    assert set(cancer[:, 0, 1]) == {1, 2} and set(cancer[:, 1, 0]) == {0, 1}
    assert cancer[0].sum(axis=1).tolist() == [42, 72]
    for name in IMPLEMENTATIONS:
        mistakes = np.sum(matrices("mnist", name), axis=0)
        np.fill_diagonal(mistakes, 0)
        assert np.unravel_index(mistakes.argmax(), mistakes.shape) == (4, 9)


def test_statements_about_time_and_memory_hold():
    summary = summarize(load_runs(RESULTS_DIR))

    def ratio(dataset, name, column, base="numpy"):
        return summary.loc[(dataset, name)][column, "mean"] / summary.loc[(dataset, base)][column, "mean"]

    for dataset in ("iris", "breast_cancer"):
        assert 6 <= ratio(dataset, "pytorch", "total_seconds") <= 8.5
        assert 17 <= ratio(dataset, "tensorflow", "total_seconds") <= 20.5
        assert summary.loc[(dataset, "keras")]["epoch_seconds", "mean"] == pytest.approx(0.049, abs=0.0005)
    for name in ("tensorflow", "keras"):
        assert round(ratio("mnist", name, "total_seconds"), 1) == 2.3
    assert round(ratio("mnist", "numpy", "inference_seconds", "pytorch"), 1) == 1.8

    mnist = summary.loc["mnist"]
    for column, first, second in (("total_seconds", "numpy", "pytorch"), ("inference_seconds", "numpy", "tensorflow")):
        gap = abs(mnist.loc[first][column, "mean"] - mnist.loc[second][column, "mean"])
        assert gap < max(mnist.loc[first][column, "std"], mnist.loc[second][column, "std"])
    assert mnist["memory_added", "mean"].idxmax() == "tensorflow"
    extra = summary["memory_import", "mean"] - summary["memory_import", "mean"].xs("numpy", level=1).mean()
    assert extra.xs("pytorch", level=1).between(415, 425).all()
    assert extra.loc[:, ["tensorflow", "keras"]].between(295, 305).all()


def test_statements_about_the_gpu_hold():
    gpu_runs = load_gpu_runs(RESULTS_DIR)
    devices = pair_devices(load_runs(RESULTS_DIR), gpu_runs)
    slowdown = {dataset: devices.loc[(dataset, "gpu")]["epoch_seconds", "mean"]
                / devices.loc[(dataset, "cpu")]["epoch_seconds", "mean"] for dataset in DATASETS}
    speedup = {dataset: devices.loc[(dataset, "cpu")]["inference_seconds", "mean"]
               / devices.loc[(dataset, "gpu")]["inference_seconds", "mean"] for dataset in DATASETS}
    difference = gpu_runs.groupby("dataset")["difference"].max()

    assert all(2 <= factor <= 4 for factor in slowdown.values())
    assert round(speedup["mnist"], 1) == 1.4 and max(speedup["iris"], speedup["breast_cancer"]) < 1
    assert difference[["iris", "breast_cancer"]].max() < 1e-6 and difference["mnist"] < 0.05
