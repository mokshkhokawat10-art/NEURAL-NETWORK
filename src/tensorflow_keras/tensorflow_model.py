"""The network in low-level TensorFlow: own variables, own training loop, automatic gradients.

It performs the same calculation as the NumPy network, but contains no backward
pass. tf.GradientTape records the forward pass and derives the gradients from it.
Keras is not used.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tensorflow as tf

from src.evaluation.metrics import History

if TYPE_CHECKING:
    from src.preprocessing.pipeline import Split

# For each output type: the activation used for predictions and the matching loss from logits.
OUTPUTS = {
    "softmax": (tf.nn.softmax, tf.nn.softmax_cross_entropy_with_logits),
    "sigmoid": (tf.nn.sigmoid, tf.nn.sigmoid_cross_entropy_with_logits),
}


class TensorFlowNetwork:
    """Dense layers with ReLU between them, and a softmax or sigmoid output."""

    def __init__(
        self,
        initial_parameters: list[tuple[np.ndarray, np.ndarray]],
        output: str,
        learning_rate: float,
    ):
        if output not in OUTPUTS:
            raise ValueError(f"Unknown output {output!r}. Expected one of: {', '.join(OUTPUTS)}")
        self.output = output
        self.output_activation, self.loss_function = OUTPUTS[output]
        self.learning_rate = learning_rate
        # Weights and biases in turn: [W1, b1, W2, b2, ...].
        self.parameters = [
            tf.Variable(array, dtype=tf.float32) for pair in initial_parameters for array in pair
        ]

        # tf.function compiles a Python function into a graph on its first call. The
        # open batch size (None) lets one graph serve every batch, including the
        # shorter last one, and whole datasets. AutoGraph, which translates Python
        # conditions and loops on tensors, is off because these functions have none.
        data = [
            tf.TensorSpec([None, self.parameters[0].shape[0]], tf.float32),  # features
            tf.TensorSpec([None, self.parameters[-1].shape[0]], tf.float32),  # targets
            tf.TensorSpec([None], tf.int64),  # labels
        ]
        rows = tf.TensorSpec([None], tf.int64)
        self.train_step = tf.function(
            self._train_step, input_signature=[*data, rows], autograph=False)
        self.evaluation_step = tf.function(
            self._evaluation_step, input_signature=data, autograph=False)

    def compute_logits(self, features: tf.Tensor) -> tf.Tensor:
        """Forward pass: z = x W + b for every layer, with ReLU between layers."""
        signal = features
        for position in range(0, len(self.parameters), 2):
            if position > 0:
                signal = tf.nn.relu(signal)
            weights, biases = self.parameters[position : position + 2]
            signal = tf.matmul(signal, weights) + biases
        return signal

    def compute_loss(self, logits: tf.Tensor, targets: tf.Tensor) -> tf.Tensor:
        return tf.reduce_mean(self.loss_function(labels=targets, logits=logits))

    def compute_gradients(
        self, features: tf.Tensor, targets: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, list[tf.Tensor]]:
        """Return the loss, the logits and dL/dp for every parameter p."""
        with tf.GradientTape() as tape:  # records every operation on the variables
            logits = self.compute_logits(features)
            loss = self.compute_loss(logits, targets)
        return loss, logits, tape.gradient(loss, self.parameters)

    def fit(self, train: Split, validation: Split, batches: list[list[np.ndarray]]) -> History:
        """Train on batches[epoch][step], each an array of training rows."""
        history = History()
        data = [tf.constant(array) for array in (train.features, train.targets, train.labels)]
        for epoch_batches in batches:
            loss_sum = correct = 0
            for rows in epoch_batches:
                loss, batch_correct = self.train_step(*data, rows)
                loss_sum += float(loss) * len(rows)
                correct += int(batch_correct)

            sample_count = sum(len(rows) for rows in epoch_batches)
            validation_loss, validation_accuracy = self.evaluate(validation)
            history.train_loss.append(loss_sum / sample_count)
            history.train_accuracy.append(correct / sample_count)
            history.validation_loss.append(validation_loss)
            history.validation_accuracy.append(validation_accuracy)
        return history

    def evaluate(self, split: Split) -> tuple[float, float]:
        """Return loss and accuracy without changing the parameters."""
        loss, correct = self.evaluation_step(split.features, split.targets, split.labels)
        return float(loss), int(correct) / len(split.labels)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return one probability per class, or for sigmoid only that of class 1."""
        return self.output_activation(self.compute_logits(features)).numpy()

    def get_parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the current (weights, biases) of every layer."""
        arrays = [parameter.numpy() for parameter in self.parameters]
        return list(zip(arrays[::2], arrays[1::2]))

    def save(self, path: Path) -> None:
        """Write a TensorFlow checkpoint: files that begin with `path`."""
        tf.train.Checkpoint(
            parameters=self.parameters,
            output=tf.Variable(self.output),
            learning_rate=tf.Variable(self.learning_rate, dtype=tf.float64),
        ).write(str(path))

    @classmethod
    def load(cls, path: Path) -> TensorFlowNetwork:
        checkpoint = tf.train.load_checkpoint(str(path))

        def read(name):
            return checkpoint.get_tensor(f"{name}/.ATTRIBUTES/VARIABLE_VALUE")

        count = sum(name.startswith("parameters/") for name in checkpoint.get_variable_to_shape_map())
        arrays = [read(f"parameters/{position}") for position in range(count)]
        return cls(
            list(zip(arrays[::2], arrays[1::2])), read("output").decode(), float(read("learning_rate"))
        )

    def _train_step(self, features, targets, labels, rows):
        """One step of gradient descent on the given rows. Returns loss and correct answers."""
        loss, logits, gradients = self.compute_gradients(
            tf.gather(features, rows), tf.gather(targets, rows)
        )
        for parameter, gradient in zip(self.parameters, gradients):
            parameter.assign_sub(self.learning_rate * gradient)  # p = p - learning_rate * dL/dp
        return loss, _count_correct(logits, tf.gather(labels, rows))

    def _evaluation_step(self, features, targets, labels):
        logits = self.compute_logits(features)
        return self.compute_loss(logits, targets), _count_correct(logits, labels)


def _count_correct(logits: tf.Tensor, labels: tf.Tensor) -> tf.Tensor:
    if logits.shape[1] == 1:
        predicted = tf.cast(logits[:, 0] > 0, tf.int64)  # the same as a probability above 0.5
    else:
        predicted = tf.argmax(logits, axis=1)
    return tf.math.count_nonzero(predicted == labels)
