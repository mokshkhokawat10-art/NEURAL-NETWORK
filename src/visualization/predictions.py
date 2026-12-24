"""Example images with the network's predictions."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.visualization.curves import SECONDARY_TEXT, TEXT


def plot_digits(
    images: np.ndarray, labels: np.ndarray, probabilities: np.ndarray,
    groups: dict[str, np.ndarray], path: Path,
) -> None:
    """Draw one row of digits per group. `groups` maps a heading to the image numbers."""
    figure = Figure(figsize=(12, 2.35 * len(groups)), dpi=150, layout="constrained", facecolor="white")
    columns = max(len(rows) for rows in groups.values())
    for container, (heading, rows) in zip(np.atleast_1d(figure.subfigures(len(groups), 1)), groups.items()):
        container.suptitle(heading, x=0.01, ha="left", fontsize=11.5, color=TEXT)
        panels = container.subplots(1, columns)
        for axes in panels:
            axes.axis("off")
        for axes, row in zip(panels, rows):
            predicted = probabilities[row].argmax()
            axes.imshow(images[row].reshape(28, 28), cmap="gray_r")
            axes.set_title(f"Predicted {predicted}\n{100 * probabilities[row, predicted]:.1f}% sure",
                           fontsize=9.5, color=TEXT)
            axes.text(0.5, -0.06, f"Correct: {labels[row]}",
                      transform=axes.transAxes, ha="center", va="top", fontsize=9.5, color=SECONDARY_TEXT)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
