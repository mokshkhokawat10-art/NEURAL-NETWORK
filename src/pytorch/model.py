"""The network as a custom PyTorch module."""

import torch
from torch import nn


class DenseNetwork(nn.Module):
    """Dense layers with ReLU between them. The output is logits.

    layer_sizes lists the inputs, the hidden units of each layer and the outputs.
    """

    def __init__(self, layer_sizes: list[int]):
        super().__init__()
        # ModuleList registers the layers, so parameters() and state_dict() find them.
        self.layers = nn.ModuleList(
            nn.Linear(inputs, units) for inputs, units in zip(layer_sizes, layer_sizes[1:])
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """z = x W^T + b for every layer, with ReLU between layers."""
        *hidden_layers, output_layer = self.layers
        signal = features
        for layer in hidden_layers:
            signal = torch.relu(layer(signal))
        return output_layer(signal)
