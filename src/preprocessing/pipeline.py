"""Turn a raw dataset into the arrays and batches that every implementation trains on."""

from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ExperimentConfig
from src.preprocessing.loaders import RawDataset, load_raw_dataset

# Every seed shares one test set. If it changed with the seed, settings chosen on one
# seed's validation data would have been tuned on another seed's test data. The value
# 1 also keeps both copies of the duplicated Iris flower out of the test set.
TEST_SPLIT_SEED = 1


@dataclass(frozen=True)
class Split:
    """One part of a prepared dataset, with one row per sample in every array."""

    features: np.ndarray  # float32, (samples, inputs)
    targets: np.ndarray  # float32, (samples, outputs), what the loss compares against
    labels: np.ndarray  # int64, (samples,), class numbers for accuracy
    indices: np.ndarray  # position of each sample in the raw dataset


@dataclass(frozen=True)
class PreparedDataset:
    train: Split
    validation: Split
    test: Split
    class_names: tuple[str, ...]


def prepare_dataset(config: ExperimentConfig, seed: int) -> PreparedDataset:
    """Load, split, scale and encode a dataset. The same seed always gives the same arrays."""
    raw = load_raw_dataset(config.dataset)
    indices = _split_indices(raw, config, seed)

    parts = [raw.features[rows] for rows in indices]
    if config.scaling == "standardize":
        parts = standardize(*parts)
    else:
        parts = [scale_pixels(part) for part in parts]

    splits = [
        Split(
            features=features.astype(np.float32),
            targets=encode_targets(raw.labels[rows], len(raw.class_names)),
            labels=raw.labels[rows],
            indices=rows,
        )
        for features, rows in zip(parts, indices)
    ]
    return PreparedDataset(*splits, class_names=raw.class_names)


def standardize(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Fill missing values, then scale each feature to mean 0 and standard deviation 1.

        z = (x - mean) / deviation

    The median used for filling, the mean and the deviation come from the
    training data only. Using the other parts would leak information about them
    into training.
    """
    scaler = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    ).fit(train)
    return [scaler.transform(part) for part in (train, *others)]


def scale_pixels(pixels: np.ndarray) -> np.ndarray:
    """Scale 8-bit pixels from 0-255 to 0-1. The range is known, so nothing is fitted."""
    return pixels.astype(np.float32) / 255


def encode_targets(labels: np.ndarray, class_count: int) -> np.ndarray:
    """Encode class numbers as the output the network should produce.

    Two classes need one sigmoid output, so the target is a single column of 0 or
    1. More classes need one softmax output each, so the target is one-hot: a row
    with 1 at the correct class and 0 elsewhere.
    """
    if class_count == 2:
        return labels.reshape(-1, 1).astype(np.float32)
    return np.eye(class_count, dtype=np.float32)[labels]


def make_batches(
    sample_count: int, batch_size: int, epochs: int, seed: int
) -> list[list[np.ndarray]]:
    """Return the training rows of every batch, as batches[epoch][step].

    Each epoch visits every sample once in a new random order. The last batch of
    an epoch is smaller when the samples do not divide evenly.
    """
    generator = np.random.default_rng(seed)
    cuts = range(batch_size, sample_count, batch_size)
    return [np.split(generator.permutation(sample_count), cuts) for _ in range(epochs)]


def _split_indices(raw: RawDataset, config: ExperimentConfig, seed: int) -> list[np.ndarray]:
    """Return the rows of the training, validation and test sets, in that order.

    The test set is always the same; the seed divides the remaining samples into
    training and validation. Splits are stratified: each keeps the class proportions
    of the data it is drawn from.
    """
    has_official_test = raw.test_start is not None
    if has_official_test == (config.test_size is not None):
        problem = ("has its own test set, so test_size must not be set" if has_official_test
                   else "has no test set of its own, so test_size must be set")
        raise ValueError(f"{config.dataset} {problem}")

    total = len(raw.labels)
    validation_count = _sample_count(config.validation_size, total)
    test_count = total - raw.test_start if has_official_test else _sample_count(config.test_size, total)
    if validation_count + test_count >= total:
        raise ValueError(f"{config.dataset}: validation_size and test_size leave no training data "
                         f"out of {total} samples")

    rows = np.arange(total)
    if has_official_test:
        rest, test = rows[:raw.test_start], rows[raw.test_start:]
    else:
        rest, test = train_test_split(
            rows, test_size=test_count, stratify=raw.labels, random_state=TEST_SPLIT_SEED
        )
    train, validation = train_test_split(
        rest, test_size=validation_count, stratify=raw.labels[rest], random_state=seed
    )
    return [train, validation, test]


def _sample_count(size: float | int, total: int) -> int:
    return size if isinstance(size, int) else round(size * total)
