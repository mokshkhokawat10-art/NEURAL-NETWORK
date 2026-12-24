"""Training, validation, saving and loading of the PyTorch network.

PyTorch supplies the gradients (autograd), the losses and the optimizer. The loops
over epochs and batches are written out, as is usual in PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from src.evaluation.metrics import History
from src.pytorch.model import DenseNetwork

if TYPE_CHECKING:
    from src.preprocessing.pipeline import Split

# For each output type: the activation used for predictions and the matching loss from
# logits. Both losses average over the batch.
OUTPUTS = {
    "softmax": (nn.Softmax(dim=1), nn.CrossEntropyLoss()),
    "sigmoid": (nn.Sigmoid(), nn.BCEWithLogitsLoss()),
}


class PyTorchNetwork:
    """A DenseNetwork together with its loss and optimizer.

    device is "cpu", or "cuda" for the separate GPU benchmark.
    """

    def __init__(
        self,
        initial_parameters: list[tuple[np.ndarray, np.ndarray]],
        output: str,
        learning_rate: float,
        device: str = "cpu",
    ):
        if output not in OUTPUTS:
            raise ValueError(f"Unknown output {output!r}. Expected one of: {', '.join(OUTPUTS)}")
        self.output = output
        self.output_activation, self.loss_function = OUTPUTS[output]
        self.learning_rate = learning_rate
        self.device = device

        self.model = DenseNetwork(
            [initial_parameters[0][0].shape[0], *(biases.size for _, biases in initial_parameters)]
        ).to(device)
        with torch.no_grad():
            for layer, (weights, biases) in zip(self.model.layers, initial_parameters):
                # PyTorch stores weights as (units, inputs), so they are transposed.
                layer.weight.copy_(torch.tensor(weights).T)
                layer.bias.copy_(torch.tensor(biases))
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)

    def fit(self, train: Split, validation: Split, batches: list[list[np.ndarray]]) -> History:
        """Train on batches[epoch][step], each an array of training rows."""
        history = History()
        features, targets, labels = self._to_tensors(train)
        for epoch_batches in batches:
            self.model.train()
            loss_sum = correct = 0
            for rows in epoch_batches:
                rows = torch.from_numpy(rows).to(self.device)
                loss, logits = self._backpropagate(features[rows], targets[rows])
                self.optimizer.step()  # p = p - learning_rate * p.grad
                loss_sum += loss.item() * len(rows)
                correct += _count_correct(logits, labels[rows])

            sample_count = sum(len(rows) for rows in epoch_batches)
            validation_loss, validation_accuracy = self.evaluate(validation)
            history.train_loss.append(loss_sum / sample_count)
            history.train_accuracy.append(correct / sample_count)
            history.validation_loss.append(validation_loss)
            history.validation_accuracy.append(validation_accuracy)
        return history

    @torch.no_grad()  # nothing is recorded for a backward pass
    def evaluate(self, split: Split) -> tuple[float, float]:
        """Return loss and accuracy without changing the parameters."""
        self.model.eval()
        features, targets, labels = self._to_tensors(split)
        logits = self.model(features)
        loss = self.loss_function(logits, targets)
        return loss.item(), _count_correct(logits, labels) / len(labels)

    def compute_gradients(
        self, features: np.ndarray, targets: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Return the loss, the logits and dL/dp for every parameter p.

        Weight gradients are returned as (inputs, units), like the shared parameters.
        """
        loss, logits = self._backpropagate(
            torch.from_numpy(features).to(self.device), torch.from_numpy(targets).to(self.device))
        gradients = [
            gradient for layer in self.model.layers
            for gradient in (layer.weight.grad.T, layer.bias.grad)
        ]
        return loss.detach(), logits.detach(), gradients

    @torch.no_grad()
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return one probability per class, or for sigmoid only that of class 1."""
        self.model.eval()
        logits = self.model(torch.from_numpy(features).to(self.device))
        return self.output_activation(logits).cpu().numpy()

    def get_parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return copies of the current (weights, biases) of every layer."""
        return [
            (layer.weight.detach().cpu().numpy().T.copy(), layer.bias.detach().cpu().numpy().copy())
            for layer in self.model.layers
        ]

    def save(self, path: Path) -> None:
        """Write the parameters and the settings needed to rebuild the network."""
        torch.save({
            "state_dict": self.model.state_dict(),
            "output": self.output,
            "learning_rate": self.learning_rate,
        }, path)

    @classmethod
    def load(cls, path: Path) -> PyTorchNetwork:
        # weights_only accepts tensors and plain values, never code.
        saved = torch.load(path, weights_only=True, map_location="cpu")
        arrays = [tensor.numpy() for tensor in saved["state_dict"].values()]
        parameters = [(weights.T, biases) for weights, biases in zip(arrays[::2], arrays[1::2])]
        return cls(parameters, saved["output"], saved["learning_rate"])

    def _to_tensors(self, split: Split) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Wrap the arrays without copying them on the CPU, or copy them to the GPU."""
        return tuple(torch.from_numpy(array).to(self.device)
                     for array in (split.features, split.targets, split.labels))

    def _backpropagate(
        self, features: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run both passes, which leaves dL/dp in p.grad. Returns the loss and the logits."""
        self.optimizer.zero_grad()  # backward() adds to p.grad, so old gradients must go first
        logits = self.model(features)  # autograd records the operations
        loss = self.loss_function(logits, targets)
        loss.backward()
        return loss, logits


def _count_correct(logits: torch.Tensor, labels: torch.Tensor) -> int:
    if logits.shape[1] == 1:
        predicted = logits[:, 0] > 0  # the same as a probability above 0.5
    else:
        predicted = logits.argmax(dim=1)
    return int((predicted == labels).sum())
