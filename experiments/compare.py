"""Build all comparison tables and figures from the recorded results.

    python main.py compare

Reads run.json, test.json and benchmark.json of every configured run. Writes figures and
CSV files to results/comparison/, and the tables into documentation/comparison.md and the
README. No number is entered by hand.

The comparison of the four implementations holds CPU results only. GPU results are read
from results/gpu/ and appear only next to PyTorch's own CPU results.
"""

import ast
import json
import re
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_single import (
    DATASETS, IMPLEMENTATION_NAMES, IMPLEMENTATIONS, RESULTS_DIR, run_directory)
from src.config import load_config
from src.visualization.comparison import (
    BLUE, ORANGE, Measure, plot_accuracy, plot_confusion_matrices, plot_dashboard, plot_measures)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGE = PROJECT_ROOT / "documentation" / "comparison.md"
README = PROJECT_ROOT / "README.md"
SCORES = ("accuracy", "precision", "recall", "f1", "loss")

PERCENT, SECONDS, MILLISECONDS = ("{:.2f}%", 100), ("{:.3f} s", 1), ("{:.3f} ms", 1000)
MEGABYTES = ("{:.0f} MB", 1)

TRAINING = Measure("Training time", "Seconds", 1, "total_seconds", {
    "startup_seconds": ("Start-up", ORANGE), "epochs_seconds": ("Epochs", BLUE)})
TRAINING_TOTAL = Measure("Training time", "Seconds", 1, "total_seconds",
                         {"total_seconds": ("Training", BLUE)})
PREDICTION = Measure("Time to predict the whole test set", "Milliseconds", 1000,
                     "inference_seconds", {"inference_seconds": ("Prediction", BLUE)})
MEMORY = Measure("Peak memory of the process", "MB", 1, "memory_peak", {
    "memory_before": ("Before training: framework and data", BLUE),
    "memory_added": ("Added by training", ORANGE)})

# The files that make up each network. The perceptron is a separate demonstration.
CODE_FILES = {
    "numpy": [f"src/neural_network/{name}.py" for name in (
        "activations", "layers", "losses", "optimizers", "backpropagation", "model")],
    "tensorflow": ["src/tensorflow_keras/tensorflow_model.py"],
    "keras": ["src/tensorflow_keras/keras_model.py"],
    "pytorch": ["src/pytorch/model.py", "src/pytorch/training.py"],
}


def load_runs(results_dir: Path) -> pd.DataFrame:
    """Return one row per configured CPU run. Refuses missing runs and GPU measurements."""
    directories = {
        (dataset, implementation, seed): run_directory(results_dir, dataset, implementation, seed)
        for dataset in DATASETS for implementation in IMPLEMENTATIONS
        for seed in load_config(dataset).seeds
    }
    files = ("run.json", "test.json", "benchmark.json")
    missing = [directory / name for directory in directories.values() for name in files
               if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} records are missing, the first is {missing[0]}. "
            "Create them with main.py train, evaluate and benchmark cpu.")

    rows = []
    for (dataset, implementation, seed), directory in directories.items():
        run, test, benchmark = (_read(directory / name) for name in files)
        if benchmark["device"] != "CPU":
            raise ValueError(f"{directory}: a result from {benchmark['device']} "
                             "does not belong in the CPU comparison")
        rows.append({
            "dataset": dataset, "implementation": implementation, "seed": seed,
            "parameter_count": run["parameter_count"],
            "train_accuracy": run["final"]["train_accuracy"],
            "validation_accuracy": run["final"]["validation_accuracy"],
            **{f"test_{score}": test[score] for score in SCORES},
            **{f"malignant_{score}": test["per_class"].get("malignant", {}).get(score)
               for score in ("precision", "recall")},
            **_performance(benchmark),
        })
    return pd.DataFrame(rows)


def load_gpu_runs(results_dir: Path) -> pd.DataFrame:
    """Return one row per configured GPU run."""
    rows = []
    for dataset in DATASETS:
        for seed in load_config(dataset).seeds:
            benchmark = _read(Path(results_dir) / "gpu" / dataset / f"seed_{seed}" / "benchmark.json")
            rows.append({"dataset": dataset, "implementation": "pytorch", "seed": seed,
                         "device": benchmark["device"], "cuda": benchmark["cuda"],
                         "gpu_memory": benchmark["gpu_memory_mb"]["peak_tensors"],
                         **_performance(benchmark)})
    return pd.DataFrame(rows)


def load_data_loading(results_dir: Path) -> pd.DataFrame:
    """Return the time to prepare each dataset, one row per seed."""
    return pd.DataFrame([
        _read(Path(results_dir) / "comparison" / "data_loading" / f"{dataset}_seed_{seed}.json")
        for dataset in DATASETS for seed in load_config(dataset).seeds])


def pair_devices(runs: pd.DataFrame, gpu_runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize PyTorch alone, on the CPU and on the GPU, indexed by (dataset, device)."""
    on_cpu = runs[runs["implementation"] == "pytorch"].assign(implementation="cpu")
    both = pd.concat([on_cpu, gpu_runs.assign(implementation="gpu")])
    return summarize(both[["dataset", "implementation", "seed", "total_seconds", "startup_seconds",
                           "epochs_seconds", "epoch_seconds", "inference_seconds"]])


def _performance(benchmark: dict) -> dict:
    memory = benchmark["memory_mb"]
    return {
        "import_seconds": benchmark["import_seconds"],
        **{name: benchmark["training"][name]
           for name in ("total_seconds", "startup_seconds", "epoch_seconds")},
        "epochs_seconds": benchmark["training"]["total_seconds"] - benchmark["training"]["startup_seconds"],
        "inference_seconds": benchmark["inference"]["seconds"],
        "samples": benchmark["inference"]["samples"],
        "memory_import": memory["after_import"],
        "memory_before": memory["before_training"],
        "memory_peak": memory["peak_training"],
        "memory_added": memory["peak_training"] - memory["before_training"],
        "difference": benchmark["difference_from_recorded_run"],
    }


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Return mean and standard deviation over the seeds for every dataset and implementation."""
    return runs.drop(columns="seed").groupby(
        ["dataset", "implementation"], sort=False).agg(["mean", "std"])


def count_code_lines(path: Path) -> int:
    """Count lines that hold code: no blank lines, comments or docstrings."""
    with tokenize.open(path) as file:
        source = file.read()
    ignored = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
               tokenize.ENDMARKER}
    lines = set()
    for token in tokenize.generate_tokens(iter(source.splitlines(keepends=True)).__next__):
        if token.type not in ignored:
            lines.update(range(token.start[0], token.end[0] + 1))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            lines.difference_update(range(node.lineno, node.end_lineno + 1))
    return len(lines)


def update_tables(page: Path, tables: dict[str, str]) -> None:
    """Replace the text between `<!-- generated: name -->` and `<!-- end -->` for every table."""
    text = page.read_text(encoding="utf-8")
    for name, table in tables.items():
        pattern = rf"(<!-- generated: {re.escape(name)} -->\n).*?(<!-- end -->)"
        text, count = re.subn(pattern, lambda found: f"{found[1]}\n{table}\n\n{found[2]}", text, flags=re.S)
        if count != 1:
            raise ValueError(f"{page.name} needs exactly one place for the table {name!r}, found {count}")
    page.write_text(text, encoding="utf-8", newline="\n")


def build_tables(runs: pd.DataFrame, loading: pd.DataFrame) -> dict[str, str]:
    """Return the CPU tables as Markdown."""
    summary = summarize(runs)
    imports = runs.groupby("implementation", sort=False)["import_seconds"]
    return {
        "networks": network_table(runs),
        "test scores": _table(summary, {
            "Accuracy": ("test_accuracy", *PERCENT), "Precision": ("test_precision", *PERCENT),
            "Recall": ("test_recall", *PERCENT), "F1": ("test_f1", *PERCENT),
            "Loss": ("test_loss", "{:.4f}", 1)}),
        "malignant": _table(summary.loc[["breast_cancer"]], {
            "Recall": ("malignant_recall", *PERCENT), "Precision": ("malignant_precision", *PERCENT)}),
        "accuracy by split": _table(summary, {
            "Training": ("train_accuracy", *PERCENT), "Validation": ("validation_accuracy", *PERCENT),
            "Test": ("test_accuracy", *PERCENT)}),
        "training time": _table(summary, {
            "Start-up": ("startup_seconds", *SECONDS), "One epoch": ("epoch_seconds", *MILLISECONDS),
            "Complete training": ("total_seconds", *SECONDS)}),
        "inference time": _table(summary, {"Whole test set": ("inference_seconds", *MILLISECONDS)}),
        "memory": _table(summary, {
            "Framework loaded": ("memory_import", *MEGABYTES),
            "Before training": ("memory_before", *MEGABYTES),
            "Peak in training": ("memory_peak", *MEGABYTES),
            "Added by training": ("memory_added", *MEGABYTES)}),
        "import time": _markdown(["Implementation", "Time to load the framework"], [
            [IMPLEMENTATION_NAMES[name], _spread(times.mean(), times.std(), "{:.2f} s", 1)]
            for name, times in imports]),
        "data loading": _markdown(["Dataset", "Samples", "First time", "Repeated"], [
            [DATASETS[name], f"{rows['samples'].iloc[0]:,}",
             *(_spread(rows[column].mean(), rows[column].std(), "{:.1f} ms", 1000)
               for column in ("first_seconds", "seconds"))]
            for name, rows in loading.groupby("dataset", sort=False)]),
        "code": _markdown(["Implementation", "Files", "Lines of code"], [
            [IMPLEMENTATION_NAMES[name], len(CODE_FILES[name]), _code_lines(name)]
            for name in CODE_FILES]),
    }


def build_readme_tables(runs: pd.DataFrame, devices: pd.DataFrame) -> dict[str, str]:
    """Return the short tables of the README."""
    summary = summarize(runs)

    def cell(dataset, name, column, form, factor, table=summary):
        values = table.loc[(dataset, name)]
        return _spread(values[column, "mean"], values[column, "std"], form, factor)

    return {
        "accuracy": _markdown(["Implementation", *DATASETS.values()], [
            [title, *(cell(dataset, name, "test_accuracy", *PERCENT) for dataset in DATASETS)]
            for name, title in IMPLEMENTATION_NAMES.items()]),
        "performance": _markdown(
            ["Implementation", "Training", "Predicting 10,000 images", "Peak memory", "Lines of code"], [
                [title, cell("mnist", name, "total_seconds", "{:.1f} s", 1),
                 cell("mnist", name, "inference_seconds", "{:.1f} ms", 1000),
                 cell("mnist", name, "memory_peak", *MEGABYTES), _code_lines(name)]
                for name, title in IMPLEMENTATION_NAMES.items()]),
        "gpu": _markdown(
            ["Dataset", "One epoch, CPU", "One epoch, GPU", "Predicting the test set, CPU",
             "Predicting the test set, GPU"], [
                [title, *(cell(dataset, device, column, "{:.2f} ms", 1000, devices)
                          for column in ("epoch_seconds", "inference_seconds") for device in ("cpu", "gpu"))]
                for dataset, title in DATASETS.items()]),
    }


def network_table(runs: pd.DataFrame) -> str:
    """Return the size of each network. It has to be the same in all four implementations."""
    rows = []
    for dataset, title in DATASETS.items():
        counts = runs[runs["dataset"] == dataset]["parameter_count"].unique()
        if len(counts) != 1:
            raise ValueError(f"The networks for {dataset} differ in size: {counts}")
        config = load_config(dataset)
        rows.append([title, f"{counts[0]:,}", ", ".join(map(str, config.hidden_layers)),
                     config.epochs, config.batch_size, len(config.seeds)])
    return _markdown(["Dataset", "Parameters", "Hidden units", "Epochs", "Batch size", "Seeds"], rows)


def _code_lines(implementation: str) -> int:
    return sum(count_code_lines(PROJECT_ROOT / file) for file in CODE_FILES[implementation])


def machine_table(machine: dict) -> str:
    libraries = ", ".join(f"{name} {version}" for name, version in machine["libraries"].items())
    return _markdown(["", ""], [
        ["Processor", f"{machine['processor']}, {machine['physical_cores']} cores, "
                      f"{machine['logical_cores']} threads"],
        ["Memory", f"{machine['memory_gb']} GB"],
        ["System", f"{machine['system']}, Python {machine['python']}"],
        ["Libraries", libraries],
        ["Threads per run", machine["threads_per_run"]],
        ["Power", "Mains" if machine["on_mains_power"] else "Battery"],
        ["Processor load before the start", f"{machine['processor_load_before_percent']:.0f}%"],
    ])


def gpu_tables(gpu_runs: pd.DataFrame, devices: pd.DataFrame, machine: dict) -> dict[str, str]:
    """Return the GPU measurements, and PyTorch on the GPU against PyTorch on the CPU."""
    gpu = machine["gpu"]

    def against(column):
        rows = []
        for dataset in DATASETS:
            cpu, cuda = (devices.loc[(dataset, device)][column] for device in ("cpu", "gpu"))
            ratio = cpu["mean"] / cuda["mean"]
            verdict = f"{ratio:.1f} times faster" if ratio >= 1 else f"{1 / ratio:.1f} times slower"
            rows.append([DATASETS[dataset], *(_spread(v["mean"], v["std"], *MILLISECONDS) for v in (cpu, cuda)),
                         verdict])
        return _markdown(["Dataset", "PyTorch on the CPU", "PyTorch on the GPU", "The GPU is"], rows)

    return {
        "gpu against cpu, epoch": against("epoch_seconds"),
        "gpu against cpu, prediction": against("inference_seconds"),
        "gpu machine": _markdown(["", ""], [
            ["Used by PyTorch", ", ".join(gpu_runs["device"].unique())],
            ["GPU memory", f"{gpu['memory_mb']} MB"],
            ["Driver, CUDA", f"{gpu['driver']}, {', '.join(gpu_runs['cuda'].unique())}"],
            ["GPU load before the start", f"{gpu['load_before_percent']}%"]]),
        "gpu": _table(summarize(gpu_runs.drop(columns=["device", "cuda"])), {
            "Start-up": ("startup_seconds", "{:.3f} s", 1),
            "One epoch": ("epoch_seconds", "{:.3f} ms", 1000),
            "Complete training": ("total_seconds", "{:.3f} s", 1),
            "Whole test set": ("inference_seconds", "{:.3f} ms", 1000),
            "Peak GPU memory": ("gpu_memory", "{:.0f} MB", 1)}, show_implementation=False),
    }


def _table(summary: pd.DataFrame, columns: dict[str, tuple], show_implementation: bool = True) -> str:
    """Return a Markdown table; columns maps a heading to (column, format, factor)."""
    rows, previous = [], None
    for (dataset, implementation), values in summary.iterrows():
        row = [DATASETS[dataset] if dataset != previous else ""]
        if show_implementation:
            row.append(IMPLEMENTATION_NAMES[implementation])
        rows.append(row + [_spread(values[column, "mean"], values[column, "std"], form, factor)
                           for column, form, factor in columns.values()])
        previous = dataset
    return _markdown(["Dataset", *(["Implementation"] if show_implementation else []), *columns], rows)


def _spread(mean: float, deviation: float, form: str, factor: float) -> str:
    number, unit = re.fullmatch(r"(\{.*?\})(.*)", form).groups()
    texts = [number.format(value * factor) for value in (mean, deviation)]
    texts = [text[1:] if float(text) == 0 and text.startswith("-") else text for text in texts]
    return f"{texts[0]} ± {texts[1]}{unit}"


def _markdown(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _draw_figures(runs: pd.DataFrame, results_dir: Path) -> None:
    """Draw the figures of the CPU comparison."""
    output, summary = Path(results_dir) / "comparison", summarize(runs)
    names = DATASETS, IMPLEMENTATION_NAMES
    plot_accuracy(runs, *names, output / "test_accuracy.png")
    for measure, file in ((TRAINING, "training_time"), (PREDICTION, "inference_time"), (MEMORY, "memory")):
        plot_measures(summary, [measure], f"{measure.title}, CPU only", *names, output / f"{file}.png")
    plot_dashboard(runs, summary, [TRAINING, PREDICTION, MEMORY],
                   "Four implementations of the same network, CPU only", *names,
                   output / "dashboard.png")

    for dataset, title in DATASETS.items():
        records = {name: [_read(run_directory(results_dir, dataset, name, seed) / "test.json")
                          for seed in load_config(dataset).seeds] for name in IMPLEMENTATIONS}
        plot_confusion_matrices(
            {IMPLEMENTATION_NAMES[name]: sum(np.array(r["confusion_matrix"]) for r in group)
             for name, group in records.items()},
            list(records["numpy"][0]["per_class"]), f"{title}: confusion matrices on the test set",
            output / f"confusion_{dataset}.png")


def all_tables(results_dir: Path) -> dict[Path, dict[str, str]]:
    """Return every generated table, grouped by the page it belongs to."""
    runs, gpu_runs = load_runs(results_dir), load_gpu_runs(results_dir)
    devices = pair_devices(runs, gpu_runs)
    machine = _read(Path(results_dir) / "comparison" / "machine.json")
    gpu_machine = _read(Path(results_dir) / "gpu" / "machine.json")
    return {
        PAGE: {
            **build_tables(runs, load_data_loading(results_dir)),
            "machine": machine_table(machine),
            **gpu_tables(gpu_runs, devices, gpu_machine),
        },
        README: build_readme_tables(runs, devices),
    }


def compare(results_dir: Path = RESULTS_DIR) -> None:
    """Rebuild every comparison table and figure from the recorded results."""
    results_dir = Path(results_dir)
    runs, gpu_runs = load_runs(results_dir), load_gpu_runs(results_dir)
    runs.to_csv(results_dir / "comparison" / "runs.csv", index=False)
    gpu_runs.to_csv(results_dir / "gpu" / "runs.csv", index=False)
    _draw_figures(runs, results_dir)
    plot_measures(pair_devices(runs, gpu_runs), [TRAINING_TOTAL, PREDICTION], "PyTorch on the CPU and on the GPU",
                  DATASETS, {"cpu": "CPU", "gpu": "GPU"}, results_dir / "gpu" / "cpu_vs_gpu.png")
    for page, tables in all_tables(results_dir).items():
        update_tables(page, tables)
