"""The TensorFlow, Keras and PyTorch networks must do the same calculation as the NumPy network."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.run_single import IMPLEMENTATIONS, load_network_class, prepare_run, train_model
from src.config import load_config
from src.neural_network.backpropagation import gradient_error
from src.neural_network.layers import initialize_parameters

DATASETS = ("iris", "breast_cancer", "mnist")
FRAMEWORKS = ("tensorflow", "keras", "pytorch")

each_framework = pytest.mark.parametrize("framework", FRAMEWORKS)
each_dataset = pytest.mark.parametrize("dataset", DATASETS)


def build(implementation, dataset, **options):
    """Return the shared data and batches, and a network with the shared initial parameters."""
    config = load_config(dataset)
    data, parameters, batches = prepare_run(config, seed=0)
    output = "sigmoid" if data.train.targets.shape[1] == 1 else "softmax"
    network_class = load_network_class(implementation)
    return data, batches, network_class(parameters, output, config.learning_rate, **options)


@each_framework
@each_dataset
def test_every_network_starts_from_identical_parameters(framework, dataset):
    manual, network = build("numpy", dataset)[2], build(framework, dataset)[2]

    for manual_pair, pair in zip(manual.get_parameters(), network.get_parameters(), strict=True):
        for expected, actual in zip(manual_pair, pair, strict=True):
            assert np.array_equal(actual, expected)
            assert actual.dtype == np.float32


@each_framework
@each_dataset
def test_automatic_gradients_match_manual_backpropagation(framework, dataset):
    data, batches, manual = build("numpy", dataset)
    network = build(framework, dataset)[2]
    rows = batches[0][0]
    features, targets = data.train.features[rows], data.train.targets[rows]

    manual_loss, _, manual_gradients = manual.compute_gradients(features, targets)
    loss, _, gradients = network.compute_gradients(features, targets)

    assert float(loss) == pytest.approx(manual_loss, rel=1e-6)
    for expected, actual in zip(manual_gradients, gradients, strict=True):
        actual = np.asarray(actual)
        assert actual.dtype == np.float32
        assert gradient_error(expected, actual) < 1e-5


@each_framework
@each_dataset
def test_one_update_changes_the_parameters_like_the_numpy_network(framework, dataset):
    data, batches, manual = build("numpy", dataset)
    network = build(framework, dataset)[2]
    before = manual.get_parameters()
    for model in (manual, network):
        model.fit(data.train, data.validation, [[batches[0][0]]])  # one epoch of one batch

    after = zip(before, manual.get_parameters(), network.get_parameters(), strict=True)
    for old_pair, expected_pair, actual_pair in after:
        for old, expected, actual in zip(old_pair, expected_pair, actual_pair):
            assert gradient_error(expected - old, actual - old) < 1e-4


@each_framework
@pytest.mark.parametrize(
    ("dataset", "epochs", "tolerance"),
    # MNIST makes many updates, and a ReLU input can round to opposite sides of 0.
    [("iris", 5, 1e-4), ("breast_cancer", 5, 1e-4), ("mnist", 1, 1e-2)],
)
def test_training_follows_the_numpy_network(framework, dataset, epochs, tolerance):
    config = replace(load_config(dataset), epochs=epochs)
    manual, manual_history = train_model(config, "numpy", seed=0)
    network, history = train_model(config, framework, seed=0)

    assert history.train_loss == pytest.approx(manual_history.train_loss, rel=tolerance)
    assert history.validation_loss == pytest.approx(manual_history.validation_loss, rel=tolerance)
    assert history.train_accuracy == pytest.approx(manual_history.train_accuracy, abs=tolerance)
    assert history.validation_accuracy == pytest.approx(manual_history.validation_accuracy, abs=tolerance)
    for (expected, _), (actual, _) in zip(manual.get_parameters(), network.get_parameters()):
        assert gradient_error(expected, actual) < tolerance


@each_framework
def test_training_is_repeatable(framework):
    config = replace(load_config("iris"), epochs=5)

    assert train_model(config, framework, 0)[1] == train_model(config, framework, 0)[1]


@each_framework
def test_training_does_not_change_the_shared_initial_parameters(framework):
    data, parameters, batches = prepare_run(replace(load_config("iris"), epochs=1), seed=0)
    original = [weights.copy() for weights, _ in parameters]
    network = load_network_class(framework)(parameters, output="softmax", learning_rate=0.1)
    network.fit(data.train, data.validation, batches)

    assert all(np.array_equal(weights, old) for (weights, _), old in zip(parameters, original))
    assert not np.array_equal(network.get_parameters()[0][0], original[0])


@each_framework
@pytest.mark.parametrize(("dataset", "outputs"), [("iris", 3), ("breast_cancer", 1)])
def test_predictions_match_the_numpy_network(framework, dataset, outputs):
    data, _, manual = build("numpy", dataset)
    probabilities = build(framework, dataset)[2].predict_proba(data.validation.features)

    assert isinstance(probabilities, np.ndarray)
    assert (probabilities.shape, probabilities.dtype) == ((len(data.validation.labels), outputs), np.float32)
    assert probabilities == pytest.approx(manual.predict_proba(data.validation.features), abs=1e-6)


@each_framework
@pytest.mark.parametrize("dataset", ["iris", "breast_cancer"])
def test_saved_network_predicts_and_continues_training_identically(tmp_path, framework, dataset):
    data, batches, network = build(framework, dataset)
    network.fit(data.train, data.validation, batches[:1])
    path = tmp_path / IMPLEMENTATIONS[framework][2]
    network.save(path)
    loaded = load_network_class(framework).load(path)

    assert np.array_equal(
        loaded.predict_proba(data.validation.features), network.predict_proba(data.validation.features))
    assert loaded.evaluate(data.validation) == network.evaluate(data.validation)
    assert (loaded.fit(data.train, data.validation, batches[1:3])
            == network.fit(data.train, data.validation, batches[1:3]))


@each_framework
def test_unknown_output_type_is_an_error(framework):
    with pytest.raises(ValueError, match="'tanh'.*softmax"):
        load_network_class(framework)(
            initialize_parameters([4, 3], seed=0), output="tanh", learning_rate=0.1)


def test_tensorflow_does_not_rebuild_its_graph_for_the_shorter_last_batch():
    data, batches, network = build("tensorflow", "iris")
    assert len({len(rows) for rows in batches[0]}) == 2
    network.fit(data.train, data.validation, batches[:2])

    assert network.train_step.experimental_get_tracing_count() == 1


@pytest.mark.parametrize("dataset", ["iris", "breast_cancer"])
def test_both_keras_apis_train_and_save_the_same_network(tmp_path, dataset):
    import keras

    from src.tensorflow_keras.keras_model import build_functional, build_sequential

    results = []
    for build_model in (build_sequential, build_functional):
        data, batches, network = build("keras", dataset, build_model=build_model)
        history = network.fit(data.train, data.validation, batches[:3])
        network.save(tmp_path / "model.keras")
        loaded = load_network_class("keras").load(tmp_path / "model.keras")
        assert isinstance(loaded.model, keras.Sequential) == (build_model is build_sequential)
        results.append((history, loaded.predict_proba(data.validation.features).tolist()))

    assert results[0] == results[1]


@pytest.mark.gpu
def test_pytorch_trains_the_same_network_on_the_gpu(tmp_path):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no GPU that PyTorch can use")
    data, batches, on_cpu = build("pytorch", "iris")
    on_gpu = build("pytorch", "iris", device="cuda")[2]
    cpu_history, gpu_history = (n.fit(data.train, data.validation, batches[:5]) for n in (on_cpu, on_gpu))
    on_gpu.save(tmp_path / "model.pt")
    loaded = load_network_class("pytorch").load(tmp_path / "model.pt")

    assert all(parameter.is_cuda for parameter in on_gpu.model.parameters())
    assert gpu_history.validation_loss == pytest.approx(cpu_history.validation_loss, rel=1e-4)
    assert on_gpu.predict_proba(data.validation.features) == pytest.approx(
        loaded.predict_proba(data.validation.features), abs=1e-5)
