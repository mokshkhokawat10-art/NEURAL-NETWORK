"""Load each dataset exactly as published, before any splitting or scaling."""

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# The file and checksum that Keras itself uses for MNIST.
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


@dataclass(frozen=True)
class RawDataset:
    """Unscaled samples with integer class labels.

    test_start is the position of the first sample of the dataset's own test
    set, or None if it has no official one.
    """

    features: np.ndarray  # (samples, inputs)
    labels: np.ndarray  # (samples,), whole numbers from 0
    class_names: tuple[str, ...]
    test_start: int | None = None


def load_raw_dataset(dataset: str) -> RawDataset:
    """Load one of the supported datasets by name."""
    if dataset not in LOADERS:
        raise ValueError(f"Unknown dataset {dataset!r}. Supported: {', '.join(LOADERS)}")
    return LOADERS[dataset]()


def _load_iris() -> RawDataset:
    source = load_iris()
    return RawDataset(source.data, source.target, tuple(map(str, source.target_names)))


def _load_breast_cancer() -> RawDataset:
    source = load_breast_cancer()
    return RawDataset(source.data, source.target, tuple(map(str, source.target_names)))


def _load_mnist() -> RawDataset:
    path = DATA_DIR / "mnist.npz"
    if not path.exists():
        _download_mnist(path)
    elif _sha256(path) != MNIST_SHA256:
        raise RuntimeError(f"{path} does not match the expected checksum, so it is damaged or not "
                           "the MNIST file. Delete it and run again to download a fresh copy.")

    with np.load(path) as source:
        images = np.concatenate([source["x_train"], source["x_test"]])
        labels = np.concatenate([source["y_train"], source["y_test"]])
        test_start = len(source["y_train"])

    # A dense layer takes one row per sample, so each 28x28 image becomes 784 values.
    return RawDataset(
        features=images.reshape(len(images), -1),
        labels=labels.astype(np.int64),
        class_names=tuple(str(digit) for digit in range(10)),
        test_start=test_start,
    )


LOADERS = {"iris": _load_iris, "breast_cancer": _load_breast_cancer, "mnist": _load_mnist}


def _download_mnist(path: Path) -> None:
    """Download to a temporary name; only a complete, verified file gets the real one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    try:
        with urlopen(MNIST_URL, timeout=30) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        if _sha256(partial) != MNIST_SHA256:
            raise RuntimeError(f"The MNIST download from {MNIST_URL} does not match the expected "
                               "checksum, so it was discarded. Try again.")
        partial.replace(path)
    except OSError as error:
        raise RuntimeError(f"Could not download MNIST from {MNIST_URL}: {error}") from error
    finally:
        partial.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
