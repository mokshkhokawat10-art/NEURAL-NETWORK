"""Diagrams of the networks: layers, units and the number of parameters between them."""

from pathlib import Path

from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from src.visualization.curves import AXIS, SECONDARY_TEXT, TEXT

INPUT, HIDDEN, OUTPUT = "#a3a3a3", "#257de0", "#f47230"
MOST_DRAWN = 10  # larger layers show their first and last units with dots between


def count_parameters(sizes: list[int]) -> list[int]:
    """Return the number of weights and biases of every layer after the input."""
    return [inputs * units + units for inputs, units in zip(sizes, sizes[1:])]


def plot_architecture(sizes: list[int], title: str, inputs: str, outputs: str, path: Path) -> None:
    """Draw every layer as a column of units, connected to the layer before it.

    `inputs` and `outputs` describe the first and last layer, such as "784 pixels".
    """
    figure = Figure(figsize=(2.6 * len(sizes) + 0.8, 4.8), dpi=150, facecolor="white")
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(-0.62, len(sizes) - 0.38), ylim=(-1.75, 11.6))
    axes.axis("off")

    columns = [_unit_heights(size) for size in sizes]
    for layer, (left, right) in enumerate(zip(columns, columns[1:])):
        axes.add_collection(LineCollection(
            [[(layer, start), (layer + 1, end)] for start in left for end in right],
            colors=AXIS, linewidths=0.6, zorder=1))
    captions = [f"Input\n{inputs}",
                *(f"Hidden layer\n{size} units, ReLU" for size in sizes[1:-1]), f"Output\n{outputs}"]
    for layer, (size, heights) in enumerate(zip(sizes, columns)):
        color = INPUT if layer == 0 else OUTPUT if layer == len(sizes) - 1 else HIDDEN
        axes.scatter([layer] * len(heights), heights, s=190, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        if size > len(heights):
            axes.scatter([layer] * 3, [4.7, 5.0, 5.3], s=7, color=SECONDARY_TEXT, zorder=3)
        axes.text(layer, -0.45, captions[layer], ha="center", va="top", fontsize=10, color=TEXT, linespacing=1.5)

    for layer, count in enumerate(count_parameters(sizes)):
        axes.text(layer + 0.5, 10.05, f"{count:,} parameters\n{sizes[layer]} × {sizes[layer + 1]} + {sizes[layer + 1]}",
                  ha="center", va="center", fontsize=9, color=SECONDARY_TEXT, linespacing=1.5)
    axes.text(-0.52, 11.15, f"{title}: {sum(count_parameters(sizes)):,} parameters",
              va="center", fontsize=13, color=TEXT)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def _unit_heights(size: int) -> list[float]:
    """Return the vertical position of each drawn unit, centered around 5."""
    if size > MOST_DRAWN:
        return [0.8, 1.7, 2.6, 3.5, 6.5, 7.4, 8.3, 9.2]
    step = 0.93
    return [5 + step * (index - (size - 1) / 2) for index in range(size)]
