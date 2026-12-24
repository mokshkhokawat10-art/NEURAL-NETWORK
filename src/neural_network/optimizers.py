"""Gradient descent."""

from src.neural_network.layers import Dense


class GradientDescent:
    """Move every parameter a small step against its gradient: w = w - learning_rate * dL/dw.

    The batch passed through the network decides the variant: all samples (batch
    gradient descent), some (mini-batch) or one (stochastic).
    """

    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate

    def step(self, layers: list) -> None:
        for layer in layers:
            if isinstance(layer, Dense):
                layer.weights -= self.learning_rate * layer.weight_gradient
                layer.biases -= self.learning_rate * layer.bias_gradient
