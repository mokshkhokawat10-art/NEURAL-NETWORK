"""The network in Keras, built with the Sequential or the Functional API.

Keras supplies what the other implementations write out. compile() sets the loss,
the optimizer and the metric. fit() contains the training loop, the backward pass
and the averaging over an epoch. What remains is to describe the network, and to
hand fit() the shared batches instead of letting it shuffle the data itself.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import keras
import numpy as np
import tensorflow as tf

from src.evaluation.metrics import History

if TYPE_CHECKING:
    from src.preprocessing.pipeline import Split

# For each output type: the activation used for predictions, the matching loss from
# logits, and the metric. A logit above 0 is the same as a probability above 0.5.
OUTPUTS = {
    "softmax": (
        keras.activations.softmax,
        lambda: keras.losses.CategoricalCrossentropy(from_logits=True),
        lambda: keras.metrics.CategoricalAccuracy(name="accuracy"),
    ),
    "sigmoid": (
        keras.activations.sigmoid,
        lambda: keras.losses.BinaryCrossentropy(from_logits=True),
        lambda: keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0),
    ),
}


def build_sequential(layer_sizes: list[int]) -> keras.Model:
    """Sequential API: list the layers in order."""
    input_count, *hidden_sizes, output_count = layer_sizes
    return keras.Sequential([
        keras.Input([input_count]),
        *(keras.layers.Dense(units, activation="relu") for units in hidden_sizes),
        keras.layers.Dense(output_count),
    ])


def build_functional(layer_sizes: list[int]) -> keras.Model:
    """Functional API: call each layer on the output of an earlier one."""
    input_count, *hidden_sizes, output_count = layer_sizes
    inputs = keras.Input([input_count])
    signal = inputs
    for units in hidden_sizes:
        signal = keras.layers.Dense(units, activation="relu")(signal)
    logits = keras.layers.Dense(output_count)(signal)
    return keras.Model(inputs, logits)


class SharedBatches(keras.utils.PyDataset):
    """Hands fit() the shared batches of all epochs, one after another.

    An index alone decides which batch is returned. Counting epochs in on_epoch_end()
    would go wrong, because Keras also calls it once before the first epoch.
    """

    def __init__(self, train: Split, batches: list[list[np.ndarray]]):
        super().__init__()
        self.train = train
        self.batches = [rows for epoch_batches in batches for rows in epoch_batches]

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        rows = self.batches[index]
        return self.train.features[rows], self.train.targets[rows]


class KerasNetwork:
    """Dense layers with ReLU between them, and a softmax or sigmoid output.

    `model` ends at the logits, like the other implementations.
    """

    def __init__(
        self,
        initial_parameters: list[tuple[np.ndarray, np.ndarray]],
        output: str,
        learning_rate: float,
        build_model: Callable[[list[int]], keras.Model] = build_sequential,
    ):
        if output not in OUTPUTS:
            raise ValueError(f"Unknown output {output!r}. Expected one of: {', '.join(OUTPUTS)}")
        self.output = output
        _, loss, accuracy = OUTPUTS[output]
        self.model = build_model(
            [initial_parameters[0][0].shape[0], *(biases.size for _, biases in initial_parameters)])
        self.model.set_weights([array for pair in initial_parameters for array in pair])
        self.model.compile(
            optimizer=keras.optimizers.SGD(learning_rate),
            loss=loss(),
            metrics=[accuracy()],
            jit_compile=False,  # never use XLA; Keras would switch it on if it found a GPU
        )

    def compute_gradients(
        self, features: np.ndarray, targets: np.ndarray
    ) -> tuple[tf.Tensor, tf.Tensor, list[tf.Tensor]]:
        """Return the loss, the logits and dL/dp for every parameter p.

        Keras has no function for this, so it takes TensorFlow's tape. fit() does the
        same internally and does not use this method.
        """
        with tf.GradientTape() as tape:
            logits = self.model(features, training=True)
            loss = self.model.loss(targets, logits)
        return loss, logits, tape.gradient(loss, self.model.trainable_variables)

    def fit(self, train: Split, validation: Split, batches: list[list[np.ndarray]]) -> History:
        """Train on batches[epoch][step], each an array of training rows."""
        record = self.model.fit(
            SharedBatches(train, batches),
            epochs=len(batches),
            steps_per_epoch=len(batches[0]),
            shuffle=False,  # the batches are already shuffled
            validation_data=(validation.features, validation.targets),
            validation_batch_size=len(validation.features),  # one full pass
            verbose=0,
        ).history
        return History(
            train_loss=record["loss"],
            train_accuracy=record["accuracy"],
            validation_loss=record["val_loss"],
            validation_accuracy=record["val_accuracy"],
        )

    def evaluate(self, split: Split) -> tuple[float, float]:
        """Return loss and accuracy without changing the parameters."""
        loss, accuracy = self.model.evaluate(
            split.features, split.targets, batch_size=len(split.features), verbose=0)
        return loss, accuracy

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return one probability per class, or for sigmoid only that of class 1."""
        activation = OUTPUTS[self.output][0]
        return keras.ops.convert_to_numpy(activation(self.model(features, training=False)))

    def get_parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return the current (weights, biases) of every layer."""
        arrays = self.model.get_weights()
        return list(zip(arrays[::2], arrays[1::2]))

    def save(self, path: Path) -> None:
        """Write the layers, weights, loss, metric and optimizer to one .keras file."""
        self.model.save(path)

    @classmethod
    def load(cls, path: Path) -> KerasNetwork:
        network = cls.__new__(cls)  # the file holds the complete model, so nothing is rebuilt
        network.model = keras.models.load_model(path)
        is_binary = isinstance(network.model.loss, keras.losses.BinaryCrossentropy)
        network.output = "sigmoid" if is_binary else "softmax"
        return network
