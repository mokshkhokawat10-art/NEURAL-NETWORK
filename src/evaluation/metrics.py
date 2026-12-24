"""The training record that every implementation returns, and the scores for its predictions."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class History:
    """Loss and accuracy with one entry per epoch.

    Training values are averaged over the epoch while the weights are changing.
    Validation values come from one full pass at the end of the epoch.
    """

    train_loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    validation_accuracy: list[float] = field(default_factory=list)


def predict_classes(probabilities: np.ndarray) -> np.ndarray:
    """Return the most probable class of each sample. One column means P(class 1)."""
    if probabilities.shape[1] == 1:
        return (probabilities[:, 0] > 0.5).astype(int)
    return probabilities.argmax(axis=1)


def classification_metrics(
    labels: np.ndarray, predicted: np.ndarray, class_names: tuple[str, ...]
) -> dict:
    """Return accuracy, precision, recall, F1 and the confusion matrix.

        precision = correct predictions of a class / all predictions of that class
        recall    = correct predictions of a class / all samples of that class
        F1        = 2 * precision * recall / (precision + recall)

    The overall precision, recall and F1 are macro averages: the plain mean over
    the classes, so every class counts the same. A ratio with nothing in its
    denominator counts as 0. Row i, column j of the confusion matrix holds the
    samples of class i that were predicted as class j.
    """
    matrix = np.zeros((len(class_names), len(class_names)), dtype=int)
    np.add.at(matrix, (labels, predicted), 1)
    correct = matrix.diagonal()
    precision = correct / np.maximum(matrix.sum(axis=0), 1)
    recall = correct / np.maximum(matrix.sum(axis=1), 1)
    total = precision + recall
    f1 = 2 * precision * recall / np.where(total > 0, total, 1)

    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f)}
            for name, p, r, f in zip(class_names, precision, recall, f1, strict=True)
        },
        "confusion_matrix": matrix.tolist(),
    }
