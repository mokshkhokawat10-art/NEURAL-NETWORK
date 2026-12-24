"""Raw data must load completely, and a bad MNIST file must never be used."""

import hashlib

import numpy as np
import pytest

from src.preprocessing import loaders
from src.preprocessing.loaders import load_raw_dataset


@pytest.fixture
def small_mnist(tmp_path, monkeypatch):
    """Serve a tiny MNIST-shaped file from disk in place of the real download."""
    source = tmp_path / "server" / "mnist.npz"
    source.parent.mkdir()
    np.savez(
        source,
        x_train=np.arange(6 * 784, dtype=np.uint8).reshape(6, 28, 28),
        y_train=np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8),
        x_test=np.full((2, 28, 28), 255, dtype=np.uint8),
        y_test=np.array([8, 9], dtype=np.uint8),
    )
    monkeypatch.setattr(loaders, "MNIST_URL", source.as_uri())
    monkeypatch.setattr(loaders, "MNIST_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(loaders, "DATA_DIR", tmp_path / "data")
    return source


@pytest.mark.parametrize(
    ("dataset", "shape", "class_counts", "class_names"),
    [
        ("iris", (150, 4), [50, 50, 50], ("setosa", "versicolor", "virginica")),
        ("breast_cancer", (569, 30), [212, 357], ("malignant", "benign")),
        # Published MNIST class counts, training and test images together.
        ("mnist", (70_000, 784),
         [6903, 7877, 6990, 7141, 6824, 6313, 6876, 7293, 6825, 6958], tuple("0123456789")),
    ],
)
def test_dataset_is_complete(dataset, shape, class_counts, class_names):
    raw = load_raw_dataset(dataset)

    assert raw.features.shape == shape
    assert np.bincount(raw.labels).tolist() == class_counts
    assert raw.class_names == class_names


def test_only_mnist_has_its_own_test_set():
    assert load_raw_dataset("iris").test_start is None
    assert load_raw_dataset("breast_cancer").test_start is None
    assert load_raw_dataset("mnist").test_start == 60_000


def test_unknown_dataset_names_the_supported_ones():
    with pytest.raises(ValueError, match=r"'cifar'.*iris, breast_cancer, mnist"):
        load_raw_dataset("cifar")


def test_mnist_images_become_rows_with_the_test_set_last(small_mnist):
    raw = load_raw_dataset("mnist")

    assert raw.features.shape == (8, 784)
    assert raw.features[0, :3].tolist() == [0, 1, 2]
    assert raw.labels.tolist() == [0, 1, 2, 3, 4, 5, 8, 9]
    assert (raw.features[raw.test_start:] == 255).all()


def test_mnist_is_downloaded_only_once(small_mnist):
    first = load_raw_dataset("mnist")
    small_mnist.unlink()

    assert np.array_equal(load_raw_dataset("mnist").features, first.features)


def test_download_with_wrong_checksum_is_rejected_and_not_kept(small_mnist, monkeypatch):
    monkeypatch.setattr(loaders, "MNIST_SHA256", "0" * 64)

    with pytest.raises(RuntimeError, match="checksum"):
        load_raw_dataset("mnist")

    assert list(loaders.DATA_DIR.iterdir()) == []


def test_damaged_local_copy_is_reported_and_left_in_place(small_mnist):
    load_raw_dataset("mnist")
    local_copy = loaders.DATA_DIR / "mnist.npz"
    local_copy.write_bytes(local_copy.read_bytes()[:-10])

    with pytest.raises(RuntimeError, match=r"checksum(.|\n)*[Dd]elete"):
        load_raw_dataset("mnist")

    assert local_copy.exists()


def test_failed_download_names_the_address_and_leaves_nothing(small_mnist):
    small_mnist.unlink()

    with pytest.raises(RuntimeError, match=r"Could not download MNIST from file:"):
        load_raw_dataset("mnist")

    assert list(loaders.DATA_DIR.iterdir()) == []
