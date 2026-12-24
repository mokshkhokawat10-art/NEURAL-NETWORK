"""Experiment settings, read from one TOML file per dataset in config/."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
SCALING_METHODS = ("standardize", "divide_by_255")


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated settings for one dataset, used unchanged by every implementation.

    Split sizes are a fraction of the whole dataset or a number of samples.
    A test_size of None means the dataset comes with its own test set.
    """

    dataset: str
    seeds: tuple[int, ...]
    threads: int
    validation_size: float | int
    scaling: str
    hidden_layers: tuple[int, ...]
    epochs: int
    batch_size: int
    learning_rate: float
    test_size: float | int | None = None

    def __post_init__(self):
        for name in ("threads", "epochs", "batch_size"):
            _require(_is_int(getattr(self, name), minimum=1), name, "a whole number of at least 1")

        _require(_is_int_list(self.hidden_layers, minimum=1), "hidden_layers",
                 "a list of whole numbers of at least 1")
        _require(_is_int_list(self.seeds, minimum=0) and len(set(self.seeds)) == len(self.seeds),
                 "seeds", "a list of different whole numbers of at least 0")

        rate = self.learning_rate
        _require(isinstance(rate, float) and math.isfinite(rate) and rate > 0,
                 "learning_rate", "a positive decimal number")

        _require(_is_split_size(self.validation_size), "validation_size",
                 "a fraction between 0 and 1 or a number of samples")
        _require(self.test_size is None or _is_split_size(self.test_size), "test_size",
                 "a fraction between 0 and 1 or a number of samples")

        _require(self.scaling in SCALING_METHODS, "scaling",
                 f"one of: {', '.join(SCALING_METHODS)}")

        fractions = [s for s in (self.validation_size, self.test_size) if isinstance(s, float)]
        if sum(fractions) >= 1:
            raise ValueError("validation_size and test_size leave no training data")


def load_config(dataset: str, directory: Path = CONFIG_DIR) -> ExperimentConfig:
    """Read and validate the settings for one dataset.

    Raises ValueError, naming the file and the setting, if anything is wrong.
    """
    path = Path(directory) / f"{dataset}.toml"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in Path(directory).glob("*.toml")))
        raise ValueError(f"No settings for dataset {dataset!r}. Available: {available}")

    try:
        settings = tomllib.loads(path.read_text(encoding="utf-8"))
        # TOML arrays load as lists; tuples keep the frozen dataclass immutable.
        settings = {k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()}
        return ExperimentConfig(dataset=dataset, **settings)
    except (ValueError, TypeError) as error:
        # A missing or misspelled setting reaches here as the dataclass's TypeError.
        raise ValueError(f"{path.name}: {error}") from error


def _require(valid: bool, name: str, expected: str) -> None:
    if not valid:
        raise ValueError(f"{name} must be {expected}")


def _is_int(value, minimum: int) -> bool:
    # bool is a subclass of int, so `threads = true` would otherwise count as 1.
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_int_list(values, minimum: int) -> bool:
    return isinstance(values, tuple) and len(values) > 0 and all(_is_int(v, minimum) for v in values)


def _is_split_size(value) -> bool:
    return _is_int(value, minimum=1) or (isinstance(value, float) and 0 < value < 1)
