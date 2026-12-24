"""The dense layer and the initial values of its weights and biases."""

import numpy as np


class Dense:
    """z = x W + b, where each row of x is one sample.

    Shapes for a batch of B samples: x (B, inputs), W (inputs, units), b (units,),
    z (B, units).
    """

    def __init__(self, weights: np.ndarray, biases: np.ndarray):
        # Copies, because training changes them and the caller's arrays are shared.
        self.weights = np.array(weights)
        self.biases = np.array(biases)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._inputs = inputs
        return inputs @ self.weights + self.biases

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        """Take dL/dz, store dL/dW and dL/db, and return dL/dx for the layer before."""
        self.weight_gradient = self._inputs.T @ gradient
        self.bias_gradient = gradient.sum(axis=0)
        return gradient @ self.weights.T


def he_normal(inputs: int, units: int, generator: np.random.Generator) -> np.ndarray:
    """Variance 2 / inputs: keeps the signal's size steady through ReLU, which drops half of it."""
    return generator.normal(0, np.sqrt(2 / inputs), size=(inputs, units))


def glorot_normal(inputs: int, units: int, generator: np.random.Generator) -> np.ndarray:
    """Variance 2 / (inputs + units): balances the forward signal and the backward gradient."""
    return generator.normal(0, np.sqrt(2 / (inputs + units)), size=(inputs, units))


def initialize_parameters(
    layer_sizes: list[int], seed: int, dtype: type = np.float32
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (weights, biases) for each dense layer, given sizes such as [4, 16, 3].

    Hidden layers are followed by ReLU and use He initialization; the output layer
    uses Glorot. Biases start at zero. Weights must be random: equal weights would
    receive equal gradients, and the units would never learn different things.
    """
    # The extra 1 keeps these numbers separate from the batch order, which uses the seed alone.
    generator = np.random.default_rng([seed, 1])
    parameters = []
    for inputs, units in zip(layer_sizes[:-1], layer_sizes[1:]):
        is_output = len(parameters) == len(layer_sizes) - 2
        initializer = glorot_normal if is_output else he_normal
        weights = initializer(inputs, units, generator).astype(dtype)
        parameters.append((weights, np.zeros(units, dtype=dtype)))
    return parameters
