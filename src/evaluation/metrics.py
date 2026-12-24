"""The training record that every implementation returns."""

from dataclasses import dataclass, field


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
