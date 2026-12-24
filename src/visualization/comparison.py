"""Figures that compare the implementations. Each one gets its numbers from the caller."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn
from matplotlib.figure import Figure

from src.visualization.curves import AXIS, GRID, SECONDARY_TEXT, TEXT

BLUE, ORANGE = "#257de0", "#f47230"
SCALE_NOTE = "Mean ± standard deviation over the seeds. Every panel has its own scale."


@dataclass(frozen=True)
class Measure:
    """What one row of bars shows. The parts are stacked: {column: (label, color)}.

    The number beside a bar is the mean and standard deviation of the `total` column.
    Values are multiplied by `factor` to get the unit.
    """

    title: str
    unit: str
    factor: float
    total: str
    parts: dict[str, tuple[str, str]]


def plot_accuracy(
    runs: pd.DataFrame, datasets: dict[str, str], names: dict[str, str], path: Path
) -> None:
    """Draw the test accuracy of every seed as a dot and the mean as a vertical line."""
    figure = _figure(12, 3.5)
    _heading(figure, 3.5, "Accuracy on the test set",
             "Each dot is one seed, the line is their mean. Every panel has its own scale.")
    _draw_accuracy(figure, runs, datasets, names)
    figure.savefig(path)


def plot_measures(
    summary: pd.DataFrame, measures: list[Measure], title: str,
    datasets: dict[str, str], names: dict[str, str], path: Path,
) -> None:
    """Draw one row of panels per measure. The summary is indexed by (dataset, name)."""
    row_height = 0.5 * len(names) + 1
    height = row_height * len(measures) + 0.8
    figure = _figure(12, height)
    _heading(figure, height, title, SCALE_NOTE)
    rows = np.atleast_1d(figure.subfigures(len(measures), 1))
    for row, measure in zip(rows, measures):
        if len(measures) > 1:
            _row_title(row, measure.title)
        _draw_bars(row, summary, measure, datasets, names)
    figure.savefig(path)


def plot_dashboard(
    runs: pd.DataFrame, summary: pd.DataFrame, measures: list[Measure], title: str,
    datasets: dict[str, str], names: dict[str, str], path: Path,
) -> None:
    """Draw accuracy and all measures in one figure."""
    height = 2.9 * (len(measures) + 1) + 0.8
    figure = _figure(12, height)
    _heading(figure, height, title, SCALE_NOTE)
    first, *others = figure.subfigures(len(measures) + 1, 1)
    _row_title(first, "Accuracy on the test set (dots: seeds, line: mean)")
    _draw_accuracy(first, runs, datasets, names)
    for row, measure in zip(others, measures):
        _row_title(row, measure.title)
        _draw_bars(row, summary, measure, datasets, names)
    figure.savefig(path)


def plot_confusion_matrices(
    matrices: dict[str, np.ndarray], class_names: list[str], title: str, path: Path
) -> None:
    """Draw one matrix per implementation: the share of each true class given each label.

    `matrices` maps a name to the counts, summed over the seeds.
    """
    large = len(class_names) > 5
    width, height = (11, 11) if large else (3.1 * len(matrices), 4.1)
    figure = _figure(width, height)
    _heading(figure, height, title, "Percent of each true class, over all seeds. Empty: none.")
    grid = figure.subplots(2 if large else 1, 2 if large else len(matrices), squeeze=False)
    for axes, (name, counts) in zip(grid.flat, matrices.items(), strict=True):
        shares = 100 * counts / counts.sum(axis=1, keepdims=True)
        text = np.vectorize(lambda share: "" if share == 0 else f"{share:.1f}")(shares)
        seaborn.heatmap(shares, annot=text, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                        square=True, linewidths=1, linecolor="white", ax=axes,
                        xticklabels=class_names, yticklabels=class_names,
                        annot_kws={"fontsize": 8 if large else 9.5})
        axes.set_title(name, loc="left", fontsize=11, color=TEXT)
        axes.set_xlabel("Predicted", color=SECONDARY_TEXT)
        axes.set_ylabel("True class", color=SECONDARY_TEXT)
        axes.tick_params(colors=SECONDARY_TEXT, length=0, labelsize=9)
    figure.savefig(path)


def _draw_accuracy(container, runs, datasets, names) -> None:
    for dataset, axes in _panels(container, datasets, names).items():
        for position, name in enumerate(names):
            values = runs[(runs["dataset"] == dataset) & (runs["implementation"] == name)]["test_accuracy"]
            spread = np.linspace(-0.2, 0.2, len(values))  # keeps equal values apart
            axes.plot([values.mean()] * 2, [position - 0.34, position + 0.34], color=ORANGE, linewidth=2)
            axes.scatter(values, position + spread, s=42, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
        axes.xaxis.set_major_formatter(lambda share, _: f"{round(100 * share, 2):g}%")
        axes.margins(x=0.12)
        axes.locator_params(axis="x", nbins=4)


def _draw_bars(container, summary, measure, datasets, names) -> None:
    for dataset, axes in _panels(container, datasets, names).items():
        rows = summary.loc[dataset].loc[list(names)]
        left = np.zeros(len(rows))
        for column, (label, color) in measure.parts.items():
            # Start-up times near 0 can come out slightly negative; a bar cannot.
            widths = (rows[column, "mean"] * measure.factor).clip(lower=0).to_numpy()
            axes.barh(range(len(rows)), widths, left=left, height=0.55, color=color, label=label,
                      edgecolor="white", linewidth=1)
            left += widths
        for position, (mean, deviation) in enumerate(rows[measure.total].to_numpy() * measure.factor):
            axes.text(left[position] + 0.02 * left.max(), position,
                      format_spread(mean, deviation), va="center", fontsize=9, color=TEXT)
        axes.set_xlim(0, left.max() * 1.55)
        axes.set_xlabel(measure.unit, color=SECONDARY_TEXT)
        axes.locator_params(axis="x", nbins=4)
    if len(measure.parts) > 1:
        handles, labels = axes.get_legend_handles_labels()
        container.legend(handles, labels, loc="outside lower left", ncols=len(measure.parts),
                         frameon=False, labelcolor=SECONDARY_TEXT, fontsize=9.5)


def _panels(container, datasets: dict[str, str], names: dict[str, str]) -> dict:
    """Return one panel per dataset with one row per name."""
    panels = dict(zip(datasets, container.subplots(1, len(datasets))))
    for dataset, axes in panels.items():
        axes.set_title(datasets[dataset], loc="left", fontsize=11, color=TEXT)
        axes.set_yticks(range(len(names)), names.values())
        axes.set_ylim(len(names) - 0.45, -0.55)
        axes.tick_params(colors=SECONDARY_TEXT, length=0)
        axes.grid(axis="x", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.spines[["top", "right", "bottom"]].set_visible(False)
        axes.spines["left"].set_color(AXIS)
    return panels


def _figure(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), dpi=150, layout="constrained", facecolor="white")


def _heading(figure: Figure, height: float, title: str, note: str) -> None:
    """Write a title and a note, and keep half an inch free for them at the top."""
    figure.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.62 / height))
    figure.text(0.01, 1 - 0.2 / height, title, va="center", fontsize=13, color=TEXT)
    figure.text(0.01, 1 - 0.46 / height, note, va="center", fontsize=9.5, color=SECONDARY_TEXT)


def _row_title(container, title: str) -> None:
    container.suptitle(title, x=0.01, ha="left", fontsize=11.5, color=TEXT, fontweight="bold")


def format_spread(mean: float, deviation: float) -> str:
    """Write both numbers with the decimals that give the mean about three digits."""
    digits = 0 if abs(mean) >= 100 else 1 if abs(mean) >= 10 else 2 if abs(mean) >= 1 else 3
    return f"{mean:.{digits}f} ± {deviation:.{digits}f}"
