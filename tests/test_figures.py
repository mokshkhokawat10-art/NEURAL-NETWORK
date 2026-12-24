"""The diagrams must show the networks that were really trained, and real predictions."""

import json

import numpy as np
import pytest

from experiments import figures
from experiments.run_single import DATASETS, RESULTS_DIR
from src.config import load_config
from src.visualization.architecture import count_parameters, plot_architecture


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_drawn_network_has_the_recorded_number_of_parameters(dataset):
    record = json.loads((RESULTS_DIR / dataset / "numpy" / "seed_0" / "run.json").read_text(encoding="utf-8"))

    assert sum(count_parameters(figures.layer_sizes(dataset))) == record["parameter_count"]


def test_parameters_are_counted_per_layer():
    assert count_parameters([784, 128, 64, 10]) == [784 * 128 + 128, 128 * 64 + 64, 64 * 10 + 10]


@pytest.mark.parametrize("sizes", ([4, 16, 3], [30, 16, 1], [784, 128, 64, 10]))
def test_an_architecture_diagram_is_saved(tmp_path, sizes):
    path = tmp_path / "new" / "network.png"
    plot_architecture(sizes, "A network", "inputs", "outputs", path)

    assert path.read_bytes().startswith(b"\x89PNG")


def test_mistakes_are_chosen_by_confidence():
    labels = np.array([0, 1, 1, 0, 1])
    probabilities = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.01, 0.99], [0.7, 0.3]])

    assert figures.most_confident_mistakes(labels, probabilities, count=2).tolist() == [3, 4]
    assert figures.most_confident_mistakes(labels, probabilities, count=9).tolist() == [3, 4, 1]


def test_predictions_are_drawn_from_the_recorded_model_only(monkeypatch, tmp_path):
    """Uses a small stand-in for the trained network and the MNIST test set."""
    generator = np.random.default_rng(0)
    features, labels = generator.random((40, 784), dtype=np.float32), np.arange(40) % 10
    probabilities = np.eye(10)[(labels + (np.arange(40) < 12)) % 10] * 0.9 + 0.01  # 12 mistakes
    monkeypatch.setattr(figures, "predict_test_digits", lambda results_dir: (features, labels, probabilities))
    record = tmp_path / "mnist" / "numpy" / "seed_0" / "test.json"
    record.parent.mkdir(parents=True)

    record.write_text(json.dumps({"accuracy": 28 / 40}), encoding="utf-8")
    assert figures.draw_predictions(tmp_path).read_bytes().startswith(b"\x89PNG")
    record.write_text(json.dumps({"accuracy": 0.9}), encoding="utf-8")
    with pytest.raises(ValueError, match="recorded accuracy"):
        figures.draw_predictions(tmp_path)
