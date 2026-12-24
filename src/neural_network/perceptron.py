"""Rosenblatt's perceptron: one artificial neuron with a step activation."""

import numpy as np


class Perceptron:
    """A neuron that answers 1 when w . x + b > 0, and 0 otherwise.

    The step has no useful gradient, so the perceptron uses its own rule: after a
    mistake, move the weights towards or away from that input.
    """

    def __init__(self, input_count: int, learning_rate: float):
        self.weights = np.zeros(input_count)
        self.bias = 0.0
        self.learning_rate = learning_rate

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (features @ self.weights + self.bias > 0).astype(int)

    def fit(self, features: np.ndarray, labels: np.ndarray, epochs: int) -> list[int]:
        """Learn one sample at a time and return the number of mistakes in each epoch."""
        mistakes = []
        for _ in range(epochs):
            mistakes.append(0)
            for sample, label in zip(features, labels):
                error = label - self.predict(sample)  # 0 if correct, otherwise +1 or -1
                self.weights += self.learning_rate * error * sample
                self.bias += self.learning_rate * error
                mistakes[-1] += int(error != 0)
        return mistakes
