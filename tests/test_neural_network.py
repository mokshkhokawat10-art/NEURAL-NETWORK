"""Every component is checked against values worked out by hand or numerical gradients."""

import math

import numpy as np
import pytest

from src.config import load_config
from src.neural_network.activations import ReLU, Sigmoid, Softmax
from src.neural_network.backpropagation import (
    backward_pass, forward_pass, gradient_error, numerical_gradient,
)
from src.neural_network.layers import Dense, glorot_normal, he_normal, initialize_parameters
from src.neural_network.losses import (
    BinaryCrossEntropy, CategoricalCrossEntropy, MeanSquaredError, SigmoidCrossEntropy,
    SoftmaxCrossEntropy,
)
from src.neural_network.model import NeuralNetwork
from src.neural_network.optimizers import GradientDescent
from src.neural_network.perceptron import Perceptron
from src.preprocessing.pipeline import make_batches, prepare_dataset

XOR_INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
XOR_TARGETS = np.array([[0], [1], [1], [0]], dtype=np.float64)


@pytest.fixture
def random():
    return np.random.default_rng(0)


def one_hot(classes, count):
    return np.eye(count)[classes]


# --- Perceptron ---

@pytest.mark.parametrize(("name", "labels"), [("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1])])
def test_perceptron_learns_linearly_separable_functions(name, labels):
    perceptron = Perceptron(input_count=2, learning_rate=0.1)
    mistakes = perceptron.fit(XOR_INPUTS, np.array(labels), epochs=20)

    assert mistakes[-1] == 0
    assert perceptron.predict(XOR_INPUTS).tolist() == labels


def test_perceptron_cannot_learn_xor():
    perceptron = Perceptron(input_count=2, learning_rate=0.1)

    assert min(perceptron.fit(XOR_INPUTS, XOR_TARGETS.ravel(), epochs=200)) > 0


# --- Activations ---

def test_relu_keeps_positive_values_only():
    relu = ReLU()

    assert relu.forward(np.array([[-2.0, 0.0, 3.0]])).tolist() == [[0.0, 0.0, 3.0]]
    assert relu.backward(np.array([[5.0, 5.0, 5.0]])).tolist() == [[0.0, 0.0, 5.0]]


def test_sigmoid_is_correct_and_never_overflows():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        values = Sigmoid().forward(np.array([[-1000.0, 0.0, math.log(3), 1000.0]]))

    assert values[0] == pytest.approx([0, 0.5, 0.75, 1])


def test_softmax_is_correct_and_never_overflows():
    with np.errstate(over="raise", invalid="raise"):
        values = Softmax().forward(np.array([[0.0, math.log(3)], [1000.0, 1000.0]]))

    assert values == pytest.approx(np.array([[0.25, 0.75], [0.5, 0.5]]))


@pytest.mark.parametrize("activation", [ReLU(), Sigmoid(), Softmax()], ids=lambda a: type(a).__name__)
def test_activation_gradient_matches_numerical_gradient(random, activation):
    inputs, upstream = random.normal(size=(5, 4)), random.normal(size=(5, 4))
    activation.forward(inputs)
    exact = activation.backward(upstream)
    estimate = numerical_gradient(lambda: np.sum(upstream * activation.forward(inputs)), inputs)

    assert gradient_error(exact, estimate) < 1e-7


# --- Losses ---

@pytest.mark.parametrize(
    ("loss", "predictions", "targets", "expected"),
    [
        (MeanSquaredError(), [[1.0], [3.0]], [[0.0], [1.0]], (1 + 4) / 2),
        (BinaryCrossEntropy(), [[0.5], [0.25]], [[1.0], [0.0]], -(math.log(0.5) + math.log(0.75)) / 2),
        (CategoricalCrossEntropy(), [[0.25, 0.75], [0.5, 0.5]], [[0.0, 1.0], [1.0, 0.0]],
         -(math.log(0.75) + math.log(0.5)) / 2),
        (SigmoidCrossEntropy(), [[0.0], [math.log(3)]], [[1.0], [0.0]],
         -(math.log(0.5) + math.log(0.25)) / 2),
        (SoftmaxCrossEntropy(), [[0.0, math.log(3)], [2.0, 2.0]], [[0.0, 1.0], [1.0, 0.0]],
         -(math.log(0.75) + math.log(0.5)) / 2),
    ],
    ids=lambda value: type(value).__name__ if hasattr(value, "forward") else "",
)
def test_loss_matches_hand_calculation(loss, predictions, targets, expected):
    assert loss.forward(np.array(predictions), np.array(targets)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "loss",
    [MeanSquaredError(), BinaryCrossEntropy(), CategoricalCrossEntropy(), SigmoidCrossEntropy(),
     SoftmaxCrossEntropy()],
    ids=lambda loss: type(loss).__name__,
)
def test_loss_gradient_matches_numerical_gradient(random, loss):
    predictions = random.uniform(0.1, 0.9, size=(6, 3))  # valid as probabilities and as logits
    targets = one_hot([0, 2, 1, 1, 0, 2], 3)
    loss.forward(predictions, targets)
    exact = loss.backward()
    estimate = numerical_gradient(lambda: loss.forward(predictions, targets), predictions)

    assert gradient_error(exact, estimate) < 1e-7


@pytest.mark.parametrize(
    ("combined", "activation", "separate"),
    [(SoftmaxCrossEntropy(), Softmax(), CategoricalCrossEntropy()),
     (SigmoidCrossEntropy(), Sigmoid(), BinaryCrossEntropy())],
    ids=["softmax", "sigmoid"],
)
def test_combined_loss_equals_activation_followed_by_loss(random, combined, activation, separate):
    logits = random.normal(size=(6, 1 if isinstance(activation, Sigmoid) else 3))
    targets = random.integers(0, 2, size=(6, 1)) if logits.shape[1] == 1 else one_hot([0, 2, 1, 1, 0, 2], 3)

    assert combined.forward(logits, targets) == pytest.approx(
        separate.forward(activation.forward(logits), targets))
    # The chain rule through both steps must give the shortcut (p - y) / batch size.
    assert combined.backward() == pytest.approx(activation.backward(separate.backward()))
    assert combined.backward() == pytest.approx((activation.forward(logits) - targets) / 6)


def test_losses_stay_finite_for_confident_wrong_predictions():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert SoftmaxCrossEntropy().forward(np.array([[1000.0, 0.0]]), np.array([[0.0, 1.0]])) == 1000
        assert SigmoidCrossEntropy().forward(np.array([[1000.0]]), np.array([[0.0]])) == 1000
        assert np.isfinite(BinaryCrossEntropy().forward(np.array([[1.0]]), np.array([[0.0]])))
        assert np.isfinite(CategoricalCrossEntropy().forward(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])))


# --- Dense layer, initialization, optimizer ---

def test_dense_layer_matches_hand_calculation():
    layer = Dense(weights=np.array([[1.0, 2.0], [3.0, 4.0]]), biases=np.array([10.0, 20.0]))

    assert layer.forward(np.array([[1.0, 1.0], [2.0, 0.0]])).tolist() == [[14.0, 26.0], [12.0, 24.0]]
    assert layer.backward(np.array([[1.0, 0.0], [0.0, 1.0]])).tolist() == [[1.0, 3.0], [2.0, 4.0]]
    assert layer.weight_gradient.tolist() == [[1.0, 2.0], [1.0, 0.0]]
    assert layer.bias_gradient.tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    ("initializer", "variance"), [(he_normal, 2 / 1000), (glorot_normal, 2 / (1000 + 500))]
)
def test_initial_weights_have_the_intended_spread(random, initializer, variance):
    weights = initializer(1000, 500, random)

    assert weights.shape == (1000, 500)
    assert weights.mean() == pytest.approx(0, abs=1e-3)
    assert weights.var() == pytest.approx(variance, rel=0.01)


@pytest.mark.parametrize(
    ("sizes", "parameter_count"),
    [([4, 16, 3], 131), ([30, 16, 1], 513), ([784, 128, 64, 10], 109_386)],
    ids=["iris", "breast_cancer", "mnist"],
)
def test_initial_parameters_match_the_approved_networks(sizes, parameter_count):
    parameters = initialize_parameters(sizes, seed=0)

    assert [weights.shape for weights, _ in parameters] == list(zip(sizes[:-1], sizes[1:]))
    assert sum(weights.size + biases.size for weights, biases in parameters) == parameter_count
    assert all((biases == 0).all() for _, biases in parameters)
    assert all(array.dtype == np.float32 for pair in parameters for array in pair)


def test_hidden_layers_use_he_and_the_output_layer_glorot():
    (hidden, _), (output, _) = initialize_parameters([500, 400, 300], seed=0)

    assert hidden.var() == pytest.approx(2 / 500, rel=0.02)
    assert output.var() == pytest.approx(2 / (400 + 300), rel=0.02)


def test_initial_parameters_depend_only_on_the_seed():
    first, repeated, other = (initialize_parameters([4, 16, 3], seed)[0][0] for seed in (0, 0, 1))

    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, other)


def test_gradient_descent_moves_against_the_gradient():
    layer = Dense(np.array([[1.0]]), np.array([2.0]))
    layer.weight_gradient, layer.bias_gradient = np.array([[10.0]]), np.array([-10.0])

    GradientDescent(learning_rate=0.1).step([layer, ReLU()])

    assert (layer.weights.item(), layer.biases.item()) == pytest.approx((0.0, 3.0))


# --- Backpropagation through whole networks ---

@pytest.mark.parametrize(
    ("sizes", "loss"),
    [([5, 8, 6, 3], SoftmaxCrossEntropy()), ([5, 8, 1], SigmoidCrossEntropy())],
    ids=["softmax, two hidden layers", "sigmoid, one hidden layer"],
)
def test_backpropagation_matches_numerical_gradients(random, sizes, loss):
    layers = []
    for weights, biases in initialize_parameters(sizes, seed=0, dtype=np.float64):
        layers += [Dense(weights, biases), ReLU()]
    layers.pop()
    inputs = random.normal(size=(7, 5))
    targets = one_hot([0, 1, 2, 0, 1, 2, 0], 3) if sizes[-1] == 3 else np.array([[0, 1, 1, 0, 1, 0, 0]]).T

    def compute_loss():
        return loss.forward(forward_pass(layers, inputs), targets)

    compute_loss()
    input_gradient = backward_pass(layers, loss.backward())

    assert gradient_error(input_gradient, numerical_gradient(compute_loss, inputs)) < 1e-6
    for layer in layers[::2]:
        assert gradient_error(layer.weight_gradient, numerical_gradient(compute_loss, layer.weights)) < 1e-6
        assert gradient_error(layer.bias_gradient, numerical_gradient(compute_loss, layer.biases)) < 1e-6


def test_worked_example_from_the_documentation():
    """The numbers in section 7.5 of documentation/mathematics.md."""
    inputs, targets = np.array([[1.0, 2.0]]), np.array([[0.0, 1.0]])
    hidden = Dense(np.array([[0.5, -1.0], [0.25, 0.5]]), np.array([0.0, -0.5]))
    output = Dense(np.array([[1.0, -1.0], [2.0, 1.0]]), np.array([0.0, 0.0]))
    layers, loss = [hidden, ReLU(), output], SoftmaxCrossEntropy()

    assert hidden.forward(inputs).tolist() == [[1.0, -0.5]]
    assert loss.forward(forward_pass(layers, inputs), targets) == pytest.approx(2.1269, abs=5e-5)
    backward_pass(layers, loss.backward())
    assert output.weight_gradient == pytest.approx(np.array([[0.8808, -0.8808], [0, 0]]), abs=5e-5)
    assert hidden.weight_gradient == pytest.approx(np.array([[1.7616, 0], [3.5232, 0]]), abs=5e-5)

    GradientDescent(learning_rate=0.01).step(layers)
    assert loss.forward(forward_pass(layers, inputs), targets) == pytest.approx(1.9147, abs=5e-5)


def test_hidden_layer_solves_xor_with_mean_squared_error():
    """The same parts, assembled by hand with a different loss."""
    hidden, output = initialize_parameters([2, 8, 1], seed=0, dtype=np.float64)
    layers = [Dense(*hidden), ReLU(), Dense(*output), Sigmoid()]
    loss, optimizer = MeanSquaredError(), GradientDescent(learning_rate=1.0)
    for _ in range(2000):
        loss.forward(forward_pass(layers, XOR_INPUTS), XOR_TARGETS)
        backward_pass(layers, loss.backward())
        optimizer.step(layers)

    assert forward_pass(layers, XOR_INPUTS).round().tolist() == XOR_TARGETS.tolist()


# --- The complete network ---

def train(dataset, seed=0, **changes):
    config = load_config(dataset)
    settings = {"epochs": config.epochs, "learning_rate": config.learning_rate, **changes}
    data = prepare_dataset(config, seed)
    sizes = [data.train.features.shape[1], *config.hidden_layers, data.train.targets.shape[1]]
    model = NeuralNetwork(
        initialize_parameters(sizes, seed),
        output="sigmoid" if sizes[-1] == 1 else "softmax",
        learning_rate=settings["learning_rate"],
    )
    batches = make_batches(len(data.train.features), config.batch_size, settings["epochs"], seed)
    return data, model, model.fit(data.train, data.validation, batches)


@pytest.mark.parametrize(("dataset", "epochs"), [("iris", 50), ("breast_cancer", 20), ("mnist", 1)])
def test_network_learns_every_dataset(dataset, epochs):
    data, _, history = train(dataset, epochs=epochs)
    most_common_class = np.bincount(data.validation.labels).max() / len(data.validation.labels)

    assert len(history.train_loss) == len(history.validation_accuracy) == epochs
    assert history.validation_accuracy[-1] > most_common_class + 0.2


def test_training_is_repeatable():
    assert train("iris", epochs=5)[2] == train("iris", epochs=5)[2]


def test_training_loss_weights_batches_by_size():
    """With frozen weights, the epoch average must equal the loss over all samples at once."""
    data, model, history = train("iris", epochs=1, learning_rate=0.0)
    loss, accuracy = model.evaluate(data.train)

    assert history.train_loss[0] == pytest.approx(loss, rel=1e-5)
    assert history.train_accuracy[0] == accuracy


def test_training_does_not_change_the_shared_initial_parameters():
    parameters = initialize_parameters([4, 16, 3], seed=0)
    original = [(weights.copy(), biases.copy()) for weights, biases in parameters]
    data = prepare_dataset(load_config("iris"), seed=0)
    model = NeuralNetwork(parameters, output="softmax", learning_rate=0.1)
    model.fit(data.train, data.validation, make_batches(90, 16, 1, seed=0))

    for (weights, biases), (old_weights, old_biases) in zip(parameters, original):
        assert np.array_equal(weights, old_weights) and np.array_equal(biases, old_biases)
    assert not np.array_equal(model.layers[0].weights, original[0][0])


def test_calculations_stay_in_32_bit():
    data, model, _ = train("breast_cancer", epochs=1)

    assert model.layers[0].weights.dtype == np.float32
    assert model.predict_proba(data.validation.features).dtype == np.float32


@pytest.mark.parametrize(("dataset", "outputs"), [("iris", 3), ("breast_cancer", 1)])
def test_predictions_are_probabilities(dataset, outputs):
    data, model, _ = train(dataset, epochs=2)
    probabilities = model.predict_proba(data.validation.features)

    assert probabilities.shape == (len(data.validation.labels), outputs)
    assert probabilities.min() >= 0 and probabilities.max() <= 1
    if outputs > 1:
        assert probabilities.sum(axis=1) == pytest.approx(1)


@pytest.mark.parametrize("dataset", ["iris", "breast_cancer"])
def test_saved_network_makes_the_same_predictions(tmp_path, dataset):
    data, model, _ = train(dataset, epochs=2)
    model.save(tmp_path / "model.npz")
    loaded = NeuralNetwork.load(tmp_path / "model.npz")

    assert np.array_equal(
        loaded.predict_proba(data.validation.features), model.predict_proba(data.validation.features)
    )
    assert loaded.evaluate(data.validation) == model.evaluate(data.validation)
    assert loaded.optimizer.learning_rate == model.optimizer.learning_rate


def test_unknown_output_type_is_an_error():
    with pytest.raises(ValueError, match="'tanh'.*softmax"):
        NeuralNetwork(initialize_parameters([4, 3], seed=0), output="tanh", learning_rate=0.1)
