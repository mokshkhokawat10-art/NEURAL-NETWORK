"""Activation functions.

forward() returns a = f(z) and remembers what the reverse pass needs.
backward() receives dL/da and returns dL/dz by the chain rule.
"""

import numpy as np


class ReLU:
    """a = max(0, z), with da/dz = 1 for z > 0 and 0 otherwise."""

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._is_positive = inputs > 0
        return inputs * self._is_positive

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        return gradient * self._is_positive


class Sigmoid:
    """a = 1 / (1 + e^-z), with da/dz = a (1 - a)."""

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        # For z < 0 this uses the equal form e^z / (1 + e^z), so the exponent is
        # never positive and cannot overflow.
        decay = np.exp(-np.abs(inputs))
        self._outputs = np.where(inputs >= 0, 1, decay) / (1 + decay)
        return self._outputs

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        return gradient * self._outputs * (1 - self._outputs)


class Softmax:
    """a_k = e^z_k / sum_j e^z_j, applied to each row.

    Every output depends on every input of its row:
    da_k/dz_j = a_k (1 - a_k) if j = k, and -a_k a_j otherwise.
    """

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        # Subtracting the row maximum changes nothing mathematically and avoids overflow.
        exponentials = np.exp(inputs - inputs.max(axis=1, keepdims=True))
        self._outputs = exponentials / exponentials.sum(axis=1, keepdims=True)
        return self._outputs

    def backward(self, gradient: np.ndarray) -> np.ndarray:
        # Summing gradient_k * da_k/dz_j over k gives a_j (gradient_j - sum_k gradient_k a_k).
        weighted_sum = (gradient * self._outputs).sum(axis=1, keepdims=True)
        return self._outputs * (gradient - weighted_sum)
