"""The forward and reverse passes through a network, and a numerical check of the gradients."""

from collections.abc import Callable

import numpy as np


def forward_pass(layers: list, inputs: np.ndarray) -> np.ndarray:
    """Feed the inputs through every layer. Each layer remembers what backward() needs."""
    for layer in layers:
        inputs = layer.forward(inputs)
    return inputs


def backward_pass(layers: list, gradient: np.ndarray) -> np.ndarray:
    """Apply the chain rule from the last layer to the first.

    Takes the gradient of the loss with respect to the network's output. Each dense
    layer stores its own gradients on the way. Returns the gradient with respect to
    the network's input.
    """
    for layer in reversed(layers):
        gradient = layer.backward(gradient)
    return gradient


def numerical_gradient(
    function: Callable[[], float], values: np.ndarray, step: float = 1e-5
) -> np.ndarray:
    """Estimate the gradient of function() by nudging each entry of `values` both ways.

        df/dv = (f(v + step) - f(v - step)) / (2 step)

    Needs 64-bit values and two evaluations per entry, so it is only for testing.
    """
    gradient = np.zeros_like(values)
    for position in np.ndindex(values.shape):
        original = values[position]
        values[position] = original + step
        above = function()
        values[position] = original - step
        below = function()
        values[position] = original
        gradient[position] = (above - below) / (2 * step)
    return gradient


def gradient_error(exact: np.ndarray, estimate: np.ndarray) -> float:
    """Relative difference: 0 for equal gradients, 1 for completely different ones."""
    size = np.linalg.norm(exact) + np.linalg.norm(estimate)
    return float(np.linalg.norm(exact - estimate) / size) if size > 0 else 0.0
