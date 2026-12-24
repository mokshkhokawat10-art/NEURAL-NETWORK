"""Runs must be recorded truthfully, and test data must never reach training or tuning."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.check_agreement import check_run, compare_histories, nudge
from experiments.run_single import IMPLEMENTATIONS, run, train_model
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


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_training_works_without_the_test_set(without_test_data, implementation):
    _, history = train_model(replace(load_config("iris"), epochs=3), implementation, seed=0)

    assert len(history.validation_loss) == 3


def test_tuning_works_without_the_test_set(without_test_data):
    config = replace(load_config("iris"), epochs=3)

    _, history = train_model(config, "numpy", seed=0)

    assert [row["validation_loss"] for row in validation_curve(config, seed=0)] == history.validation_loss


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_run_records_every_epoch_and_the_settings_used(tmp_path, implementation):
    config = replace(load_config("iris"), epochs=5)
    directory = run(config, implementation, seed=1, results_dir=tmp_path)
    history = pd.read_csv(directory / "history.csv")
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))

    assert directory == tmp_path / "iris" / implementation / "seed_1"
    assert history.columns.tolist() == ["epoch", *METRICS]
    assert history["epoch"].tolist() == list(range(1, config.epochs + 1))
    assert record["settings"]["learning_rate"] == config.learning_rate
    assert (record["dataset"], record["implementation"], record["seed"]) == ("iris", implementation, 1)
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


def test_history_comparison_reports_the_largest_difference_of_any_epoch():
    reference = pd.DataFrame({"train_loss": [1.0, 0.5], "validation_loss": [2.0, 1.0],
                              "train_accuracy": [0.5, 0.9], "validation_accuracy": [0.5, 0.8]})
    other = pd.DataFrame({"train_loss": [1.0, 0.4], "validation_loss": [2.1, 1.0],
                          "train_accuracy": [0.5, 0.9], "validation_accuracy": [0.6, 0.8]})

    assert compare_histories(reference, other) == pytest.approx(
        {"train_loss": 0.2, "validation_loss": 0.05, "accuracy": 0.1})


def test_histories_of_different_length_cannot_be_compared():
    history = pd.DataFrame({name: [1.0, 1.0] for name in METRICS})

    with pytest.raises(ValueError, match="2 and 1 epochs"):
        compare_histories(history, history.head(1))


def test_nudge_changes_weights_by_rounding_error_only():
    weights = np.random.default_rng(0).normal(size=(50, 40)).astype(np.float32)
    ((nudged, biases),) = nudge([(weights, np.zeros(40, dtype=np.float32))])

    assert nudged.dtype == np.float32
    assert 0 < np.abs(nudged / weights - 1).max() < 3e-7
    assert (biases == 0).all()


@pytest.mark.parametrize("compared", ["tensorflow", "keras", "pytorch", "nudged_numpy"])
def test_agreement_check_uses_the_recorded_runs(tmp_path, compared):
    config = load_config("breast_cancer")
    run(config, "numpy", seed=0, results_dir=tmp_path)
    if compared != "nudged_numpy":
        run(config, compared, seed=0, results_dir=tmp_path)
    row = check_run("breast_cancer", 0, compared, tmp_path)

    assert (row["dataset"], row["seed"]) == ("breast_cancer", 0)
    assert 0 < row["gradients"] < 1e-4
    assert 0 < row["final_parameters"] < 1e-2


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


@pytest.mark.parametrize(
    ("implementation", "unavailable"),
    # Keras runs on TensorFlow, and TensorFlow itself imports Keras.
    [("numpy", ["tensorflow", "keras", "torch"]), ("tensorflow", ["torch"]),
     ("keras", ["torch", "src.tensorflow_keras.tensorflow_model"]),
     ("pytorch", ["tensorflow", "keras"])],
)
def test_each_implementation_runs_without_the_other_frameworks(tmp_path, implementation, unavailable):
    code = f'''
import sys
from dataclasses import replace
from pathlib import Path
from src.runtime import configure_process
configure_process(threads=2)

class WithoutFrameworks:
    """An import finder that reports the given modules as not installed."""
    def __init__(self, finder):
        self.finder = finder
    def find_spec(self, name, path=None, target=None):
        return None if name in {unavailable} else self.finder.find_spec(name, path, target)
    def __getattr__(self, name):
        return getattr(self.finder, name)

sys.meta_path[:] = [WithoutFrameworks(finder) for finder in sys.meta_path]
from experiments.run_single import run
from src.config import load_config
run(replace(load_config("iris"), epochs=2), {implementation!r}, seed=0, results_dir=Path(sys.argv[1]))
'''
    completed = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=110)

    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "iris" / implementation / "seed_0" / "run.json").is_file()


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_no_implementation_imports_another(implementation):
    code = f"""
import sys
from experiments.run_single import IMPLEMENTATIONS, load_network_class
load_network_class({implementation!r})
others = {{module for name, (module, *_) in IMPLEMENTATIONS.items() if name != {implementation!r}}}
print(sorted(others & set(sys.modules)))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)

    assert completed.stdout.strip() == "[]", completed.stderr
