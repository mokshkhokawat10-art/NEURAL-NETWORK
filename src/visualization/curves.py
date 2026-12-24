"""Learning curves: loss and accuracy per epoch for training and validation data."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

SERIES = {"train": ("Training", "#257de0"), "validation": ("Validation", "#f47230")}
TEXT, SECONDARY_TEXT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def plot_learning_curves(histories: pd.DataFrame, title: str, path: Path) -> None:
    """Draw the mean over all seeds as a line and the lowest-to-highest range as shading.

    `histories` holds the rows of every history.csv, with an added "seed" column.
    """
    figure = Figure(figsize=(10, 4.4), dpi=150, layout="constrained", facecolor="white")
    by_epoch = histories.groupby("epoch")

    for axes, metric in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for split, (label, color) in SERIES.items():
            values = by_epoch[f"{split}_{metric}"]
            epochs = values.mean().index
            axes.fill_between(epochs, values.min(), values.max(), color=color, alpha=0.15, linewidth=0)
            axes.plot(epochs, values.mean(), color=color, linewidth=2, label=label,
                      solid_capstyle="round", solid_joinstyle="round")
        axes.set_title(metric.capitalize(), loc="left", fontsize=11, color=TEXT)
        axes.set_xlabel("Epoch", color=SECONDARY_TEXT)
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.tick_params(colors=SECONDARY_TEXT, length=0)
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.spines["bottom"].set_color(AXIS)
        if metric == "loss":
            axes.set_ylim(bottom=0)
            axes.legend(frameon=False, labelcolor=SECONDARY_TEXT)
        else:
            axes.yaxis.set_major_formatter(lambda share, _: f"{round(100 * share, 2):g}%")

    seed_count = histories["seed"].nunique()
    figure.suptitle(f"{title}\n", x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.925, f"Line: mean of {seed_count} seeds. Shading: lowest to highest seed.",
                va="center", fontsize=9.5, color=SECONDARY_TEXT)
    figure.savefig(path)
