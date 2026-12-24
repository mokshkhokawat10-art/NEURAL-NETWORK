"""The complete NumPy network: dense layers with ReLU, trained by gradient descent."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.evaluation.metrics import History
from src.neural_network.activations import ReLU, Sigmoid, Softmax
from src.neural_network.backpropagation import backward_pass, forward_pass
from src.neural_network.layers import Dense
from src.neural_network.losses import SigmoidCrossEntropy, SoftmaxCrossEntropy
from src.neural_network.optimizers import GradientDescent

if TYPE_CHECKING:  # for type hints only, so that this module really needs nothing but NumPy
    from src.preprocessing.pipeline import Split

# For each output type: the activation used for predictions and the matching loss.
OUTPUTS = {"softmax": (Softmax, SoftmaxCrossEntropy), "sigmoid": (Sigmoid, SigmoidCrossEntropy)}


class NeuralNetwork:
    """Dense layers with ReLU between them, and a softmax or sigmoid output.

    `layers` ends at the logits. The loss works on logits directly, and only
    predict_proba() applies the output activation.
    """

    def __init__(
        self,
        initial_parameters: list[tuple[np.ndarray, np.ndarray]],
        output: str,
        learning_rate: float,
    ):
        if output not in OUTPUTS:
            raise ValueError(f"Unknown output {output!r}. Expected one of: {', '.join(OUTPUTS)}")
        activation, loss = OUTPUTS[output]
        self.output = output
        self.output_activation = activation()
        self.loss = loss()
        self.optimizer = GradientDescent(learning_rate)

        self.layers = []
        for weights, biases in initial_parameters:
            self.layers += [Dense(weights, biases), ReLU()]
        self.layers.pop()  # no ReLU after the output layer

    def compute_gradients(
        self, features: np.ndarray, targets: np.ndarray
    ) -> tuple[float, np.ndarray, list[np.ndarray]]:
        """Return the loss, the logits and dL/dp for every parameter: [dW1, db1, dW2, ...]."""
        logits = forward_pass(self.layers, features)
        loss = self.loss.forward(logits, targets)
        backward_pass(self.layers, self.loss.backward())
        gradients = [
            gradient for layer in self.layers[::2]
            for gradient in (layer.weight_gradient, layer.bias_gradient)
        ]
        return loss, logits, gradients

    def fit(self, train: Split, validation: Split, batches: list[list[np.ndarray]]) -> History:
        """Train on batches[epoch][step], each an array of training rows."""
        history = History()
        for epoch_batches in batches:
            loss_sum = correct = 0
            for rows in epoch_batches:
                loss, logits, _ = self.compute_gradients(train.features[rows], train.targets[rows])
                self.optimizer.step(self.layers)
                loss_sum += loss * len(rows)
                correct += _count_correct(logits, train.labels[rows])

            sample_count = sum(len(rows) for rows in epoch_batches)
            validation_loss, validation_accuracy = self.evaluate(validation)
            history.train_loss.append(loss_sum / sample_count)
            history.train_accuracy.append(correct / sample_count)
            history.validation_loss.append(validation_loss)
            history.validation_accuracy.append(validation_accuracy)
        return history

    def evaluate(self, split: Split) -> tuple[float, float]:
        """Return loss and accuracy without changing the weights."""
        logits = forward_pass(self.layers, split.features)
        loss = self.loss.forward(logits, split.targets)
        return loss, _count_correct(logits, split.labels) / len(split.labels)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return one probability per class, or for sigmoid only that of class 1."""
        return self.output_activation.forward(forward_pass(self.layers, features))

    def get_parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return copies of the current (weights, biases) of every layer."""
        return [(layer.weights.copy(), layer.biases.copy()) for layer in self.layers[::2]]

    def save(self, path: Path) -> None:
        arrays = {}
        for number, (weights, biases) in enumerate(self.get_parameters()):
            arrays[f"weights_{number}"] = weights
            arrays[f"biases_{number}"] = biases
        np.savez(path, output=self.output, learning_rate=self.optimizer.learning_rate, **arrays)

    @classmethod
    def load(cls, path: Path) -> NeuralNetwork:
        with np.load(path) as saved:
            layer_count = sum(name.startswith("weights_") for name in saved)
            parameters = [(saved[f"weights_{n}"], saved[f"biases_{n}"]) for n in range(layer_count)]
            return cls(parameters, str(saved["output"]), float(saved["learning_rate"]))


def _count_correct(logits: np.ndarray, labels: np.ndarray) -> int:
    if logits.shape[1] == 1:
        predicted = logits[:, 0] > 0  # the same as a probability above 0.5
    else:
        predicted = logits.argmax(axis=1)
    return int(np.sum(predicted == labels))
