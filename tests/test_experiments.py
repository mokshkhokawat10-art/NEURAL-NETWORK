"""Runs must be recorded truthfully, and test data must never reach training or tuning."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.run_single import run, train_model
from experiments.select_settings import choose_settings, validation_curve
from src.config import load_config
from src.neural_network.model import NeuralNetwork
from src.preprocessing import pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = ["train_loss", "train_accuracy", "validation_loss", "validation_accuracy"]


@pytest.fixture
def without_test_data(monkeypatch):
    """Remove the test set, so any attempt to use it fails."""
    prepare = pipeline.prepare_dataset
    monkeypatch.setattr(
        pipeline, "prepare_dataset", lambda config, seed: replace(prepare(config, seed), test=None)
    )


def test_training_and_tuning_work_without_the_test_set(without_test_data):
    config = replace(load_config("iris"), epochs=3)

    _, history = train_model(config, "numpy", seed=0)
    curve = validation_curve(config, seed=0)

    assert len(history.validation_loss) == 3
    assert [row["validation_loss"] for row in curve] == history.validation_loss


def test_run_records_every_epoch_and_the_settings_used(tmp_path):
    config = load_config("iris")
    directory = run(config, "numpy", seed=1, results_dir=tmp_path)
    history = pd.read_csv(directory / "history.csv")
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))

    assert directory == tmp_path / "iris" / "numpy" / "seed_1"
    assert history.columns.tolist() == ["epoch", *METRICS]
    assert history["epoch"].tolist() == list(range(1, config.epochs + 1))
    assert record["settings"]["learning_rate"] == config.learning_rate
    assert (record["dataset"], record["implementation"], record["seed"]) == ("iris", "numpy", 1)
    assert record["layer_sizes"] == [4, 16, 3]
    assert record["parameter_count"] == 131
    assert record["final"] == pytest.approx(history.iloc[-1][METRICS].to_dict())


def test_saved_model_reproduces_the_recorded_validation_result(tmp_path):
    config = load_config("iris")
    directory = run(config, "numpy", seed=0, results_dir=tmp_path)
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    model = NeuralNetwork.load(directory / "model.npz")
    loss, accuracy = model.evaluate(pipeline.prepare_dataset(config, seed=0).validation)

    assert (loss, accuracy) == pytest.approx(
        (record["final"]["validation_loss"], record["final"]["validation_accuracy"]))


def test_unknown_implementation_is_an_error():
    with pytest.raises(ValueError, match="'jax'.*numpy"):
        train_model(load_config("iris"), "jax", seed=0)


def curves(learning_rate, *losses_by_seed):
    return [
        {"learning_rate": learning_rate, "batch_size": 16, "seed": seed, "epoch": epoch,
         "validation_loss": loss, "validation_accuracy": 0.9}
        for seed, losses in enumerate(losses_by_seed)
        for epoch, loss in enumerate(losses, start=1)
    ]


def test_selection_averages_over_seeds():
    # Rate 0.1 has the single best value (0.1), but 0.2 is better on average, at epoch 2.
    table = choose_settings(pd.DataFrame(
        curves(0.1, [0.9, 0.1, 0.8], [0.9, 0.9, 0.8]) + curves(0.2, [0.6, 0.3, 0.4], [0.6, 0.3, 0.4])
    ), window=1)
    best = table.iloc[0]

    assert (best["learning_rate"], best["batch_size"], best["epochs"]) == (0.2, 16, 2)
    assert best["validation_loss_mean"] == pytest.approx(0.3)
    assert len(table) == 2


def test_selection_ignores_a_single_lucky_epoch():
    # Rate 0.1 dips to 0.1 once between epochs at 0.9. Rate 0.2 is steadily good around epoch 4.
    table = choose_settings(pd.DataFrame(
        curves(0.1, [0.9, 0.9, 0.1, 0.9, 0.9]) + curves(0.2, [0.9, 0.5, 0.4, 0.3, 0.4])
    ), window=3)
    best = table.iloc[0]

    assert (best["learning_rate"], best["epochs"]) == (0.2, 5)
    assert best["validation_loss_mean"] == pytest.approx((0.3 + 0.4) / 2)


@pytest.mark.parametrize("failure", [np.nan, np.inf])
def test_selection_rejects_settings_that_fail_for_any_seed(failure):
    table = choose_settings(pd.DataFrame(
        curves(5.0, [0.1, 0.1], [0.1, failure]) + curves(0.1, [0.5, 0.4], [0.5, 0.4])
    ), window=1)

    assert table["learning_rate"].tolist() == [0.1]


def test_train_command_runs_every_seed_and_draws_the_curves(tmp_path):
    completed = subprocess.run(
        [sys.executable, "main.py", "train", "--dataset", "iris", "--implementation", "numpy",
         "--results-dir", str(tmp_path)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=110,
    )
    assert completed.returncode == 0, completed.stderr
    directory = tmp_path / "iris" / "numpy"

    assert sorted(path.name for path in directory.glob("seed_*")) == [f"seed_{n}" for n in range(5)]
    assert (directory / "learning_curves.png").read_bytes().startswith(b"\x89PNG")
    assert "Validation accuracy" in completed.stdout


def test_numpy_network_loads_no_other_machine_learning_library():
    code = ("import sys, src.neural_network.model; "
            "print([m for m in ('sklearn', 'tensorflow', 'keras', 'torch') if m in sys.modules])")
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)

    assert completed.stdout.strip() == "[]", completed.stderr
