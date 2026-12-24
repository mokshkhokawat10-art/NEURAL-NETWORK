"""The low-level TensorFlow network must do the same calculation as the NumPy network."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.run_single import prepare_run, train_model
from src.config import load_config
from src.neural_network.backpropagation import gradient_error
from src.neural_network.layers import initialize_parameters
from src.neural_network.model import NeuralNetwork
from src.tensorflow_keras.tensorflow_model import TensorFlowNetwork

DATASETS = ("iris", "breast_cancer", "mnist")


def build_both(dataset):
    """Return the shared data and batches, and both networks with the same initial parameters."""
    config = load_config(dataset)
    data, parameters, batches = prepare_run(config, seed=0)
    output = "sigmoid" if data.train.targets.shape[1] == 1 else "softmax"
    networks = [kind(parameters, output, config.learning_rate) for kind in (NeuralNetwork, TensorFlowNetwork)]
    return data, batches, *networks


def train_both(dataset, epochs):
    config = replace(load_config(dataset), epochs=epochs)
    return train_model(config, "numpy", seed=0), train_model(config, "tensorflow", seed=0)


@pytest.mark.parametrize("dataset", DATASETS)
def test_both_networks_start_from_identical_parameters(dataset):
    _, _, manual, automatic = build_both(dataset)

    for manual_pair, automatic_pair in zip(manual.get_parameters(), automatic.get_parameters(), strict=True):
        for expected, actual in zip(manual_pair, automatic_pair, strict=True):
            assert np.array_equal(actual, expected)
            assert actual.dtype == np.float32


@pytest.mark.parametrize("dataset", DATASETS)
def test_automatic_gradients_match_manual_backpropagation(dataset):
    data, batches, manual, automatic = build_both(dataset)
    rows = batches[0][0]
    features, targets = data.train.features[rows], data.train.targets[rows]

    manual_loss, _, manual_gradients = manual.compute_gradients(features, targets)
    loss, _, gradients = automatic.compute_gradients(features, targets)

    assert float(loss) == pytest.approx(manual_loss, rel=1e-6)
    for expected, actual in zip(manual_gradients, gradients, strict=True):
        assert actual.dtype == np.float32
        assert gradient_error(expected, np.asarray(actual)) < 1e-5


@pytest.mark.parametrize("dataset", DATASETS)
def test_one_update_changes_the_parameters_like_the_numpy_network(dataset):
    data, batches, manual, automatic = build_both(dataset)
    before = manual.get_parameters()
    for model in (manual, automatic):
        model.fit(data.train, data.validation, [[batches[0][0]]])  # one epoch of one batch

    after = zip(before, manual.get_parameters(), automatic.get_parameters(), strict=True)
    for old_pair, expected_pair, actual_pair in after:
        for old, expected, actual in zip(old_pair, expected_pair, actual_pair):
            assert gradient_error(expected - old, actual - old) < 1e-4


@pytest.mark.parametrize(
    ("dataset", "epochs", "tolerance"),
    # MNIST makes many updates, and a ReLU input can round to opposite sides of 0.
    [("iris", 5, 1e-4), ("breast_cancer", 5, 1e-4), ("mnist", 1, 1e-2)],
)
def test_training_follows_the_numpy_network(dataset, epochs, tolerance):
    (manual, manual_history), (automatic, history) = train_both(dataset, epochs)

    assert history.train_loss == pytest.approx(manual_history.train_loss, rel=tolerance)
    assert history.validation_loss == pytest.approx(manual_history.validation_loss, rel=tolerance)
    assert history.train_accuracy == pytest.approx(manual_history.train_accuracy, abs=tolerance)
    assert history.validation_accuracy == pytest.approx(manual_history.validation_accuracy, abs=tolerance)
    for (expected, _), (actual, _) in zip(manual.get_parameters(), automatic.get_parameters()):
        assert gradient_error(expected, actual) < tolerance


def test_training_is_repeatable():
    config = replace(load_config("iris"), epochs=5)

    assert train_model(config, "tensorflow", 0)[1] == train_model(config, "tensorflow", 0)[1]


def test_training_does_not_change_the_shared_initial_parameters():
    data, parameters, batches = prepare_run(replace(load_config("iris"), epochs=1), seed=0)
    original = [weights.copy() for weights, _ in parameters]
    model = TensorFlowNetwork(parameters, output="softmax", learning_rate=0.1)
    model.fit(data.train, data.validation, batches)

    assert all(np.array_equal(weights, old) for (weights, _), old in zip(parameters, original))
    assert not np.array_equal(model.get_parameters()[0][0], original[0])


def test_shorter_last_batch_does_not_rebuild_the_graph():
    data, batches, _, model = build_both("iris")
    assert len({len(rows) for rows in batches[0]}) == 2
    model.fit(data.train, data.validation, batches[:2])

    assert model.train_step.experimental_get_tracing_count() == 1


@pytest.mark.parametrize(("dataset", "outputs"), [("iris", 3), ("breast_cancer", 1)])
def test_predictions_match_the_numpy_network(dataset, outputs):
    data, _, manual, automatic = build_both(dataset)
    probabilities = automatic.predict_proba(data.validation.features)

    assert isinstance(probabilities, np.ndarray)
    assert (probabilities.shape, probabilities.dtype) == ((len(data.validation.labels), outputs), np.float32)
    assert probabilities == pytest.approx(manual.predict_proba(data.validation.features), abs=1e-6)


@pytest.mark.parametrize("dataset", ["iris", "breast_cancer"])
def test_saved_network_makes_the_same_predictions(tmp_path, dataset):
    model, _ = train_model(replace(load_config(dataset), epochs=2), "tensorflow", seed=0)
    validation = prepare_run(load_config(dataset), seed=0)[0].validation
    model.save(tmp_path / "model.ckpt")
    loaded = TensorFlowNetwork.load(tmp_path / "model.ckpt")

    assert np.array_equal(
        loaded.predict_proba(validation.features), model.predict_proba(validation.features))
    assert loaded.evaluate(validation) == model.evaluate(validation)
    assert loaded.learning_rate == model.learning_rate


def test_unknown_output_type_is_an_error():
    with pytest.raises(ValueError, match="'tanh'.*softmax"):
        TensorFlowNetwork(initialize_parameters([4, 3], seed=0), output="tanh", learning_rate=0.1)
