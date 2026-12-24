"""Loss functions.

forward() returns the loss as one number, averaged over the batch.
backward() returns its gradient with respect to the predictions.
"""

import numpy as np

# Keeps probabilities away from 0 and 1, where the logarithm is infinite.
SMALLEST_PROBABILITY = 1e-7


class MeanSquaredError:
    """L = mean of (p - y)^2, with dL/dp = 2 (p - y) / number of values."""

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        self._difference = predictions - targets
        return float(np.mean(self._difference**2))

    def backward(self) -> np.ndarray:
        return 2 * self._difference / self._difference.size


class BinaryCrossEntropy:
    """L = -mean of [y log p + (1 - y) log(1 - p)], for probabilities p."""

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        p = np.clip(predictions, SMALLEST_PROBABILITY, 1 - SMALLEST_PROBABILITY)
        self._probabilities, self._targets = p, targets
        return float(-np.mean(targets * np.log(p) + (1 - targets) * np.log(1 - p)))

    def backward(self) -> np.ndarray:
        p, y = self._probabilities, self._targets
        return (p - y) / (p * (1 - p)) / p.size


class CategoricalCrossEntropy:
    """L = -(1/B) sum of y log p, for rows of probabilities p and one-hot rows y."""

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        self._probabilities = np.clip(predictions, SMALLEST_PROBABILITY, 1)
        self._targets = targets
        return float(-np.sum(targets * np.log(self._probabilities)) / len(targets))

    def backward(self) -> np.ndarray:
        return -self._targets / self._probabilities / len(self._targets)


class SigmoidCrossEntropy:
    """Sigmoid and binary cross-entropy in one step, computed from logits z.

        L = mean of [max(z, 0) - z y + log(1 + e^-|z|)]
        dL/dz = (p - y) / number of values, where p = sigmoid(z)

    Equal to the two separate steps, but exact even when p rounds to 0 or 1.
    """

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        decay = np.exp(-np.abs(logits))
        self._probabilities = np.where(logits >= 0, 1, decay) / (1 + decay)
        self._targets = targets
        return float(np.mean(np.maximum(logits, 0) - logits * targets + np.log1p(decay)))

    def backward(self) -> np.ndarray:
        return (self._probabilities - self._targets) / self._targets.size


class SoftmaxCrossEntropy:
    """Softmax and categorical cross-entropy in one step, computed from logits z.

        log p_k = z_k - log sum_j e^z_j
        L = -(1/B) sum of y log p
        dL/dz = (p - y) / B
    """

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        shifted = logits - logits.max(axis=1, keepdims=True)  # avoids overflow
        log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        self._probabilities, self._targets = np.exp(log_probabilities), targets
        return float(-np.sum(targets * log_probabilities) / len(targets))

    def backward(self) -> np.ndarray:
        return (self._probabilities - self._targets) / len(self._targets)
