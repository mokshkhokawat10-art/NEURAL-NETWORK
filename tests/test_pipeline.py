"""Prepared data must be repeatable, free of leakage and correctly scaled."""

from dataclasses import replace

import numpy as np
import pytest

from src.config import load_config
from src.preprocessing.loaders import load_raw_dataset
from src.preprocessing.pipeline import (
    encode_targets, make_batches, prepare_dataset, scale_pixels, standardize,
)

DATASETS = ("iris", "breast_cancer", "mnist")


@pytest.fixture(scope="module")
def prepared():
    """Every dataset prepared with seeds 0 and 1."""
    return {
        name: {seed: prepare_dataset(load_config(name), seed) for seed in (0, 1)}
        for name in DATASETS
    }


def splits_of(data):
    return data.train, data.validation, data.test


# --- Splitting ---

@pytest.mark.parametrize(
    ("dataset", "sizes"),
    [("iris", [90, 30, 30]), ("breast_cancer", [341, 114, 114]), ("mnist", [50_000, 10_000, 10_000])],
)
def test_split_sizes(prepared, dataset, sizes):
    for data in prepared[dataset].values():
        assert [len(split.features) for split in splits_of(data)] == sizes


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_sample_is_in_exactly_one_split(prepared, dataset):
    for data in prepared[dataset].values():
        used = np.concatenate([split.indices for split in splits_of(data)])

        assert np.array_equal(np.sort(used), np.arange(len(load_raw_dataset(dataset).labels)))


@pytest.mark.parametrize("dataset", DATASETS)
def test_labels_still_belong_to_their_samples(prepared, dataset):
    raw = load_raw_dataset(dataset)
    for split in splits_of(prepared[dataset][0]):
        assert np.array_equal(split.labels, raw.labels[split.indices])


@pytest.mark.parametrize("dataset", ["iris", "breast_cancer"])
def test_splits_keep_the_class_proportions(prepared, dataset):
    labels = load_raw_dataset(dataset).labels
    expected = np.bincount(labels) / len(labels)
    for split in splits_of(prepared[dataset][0]):
        assert np.bincount(split.labels) / len(split.labels) == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("dataset", DATASETS)
def test_split_depends_only_on_the_seed(prepared, dataset):
    again = prepare_dataset(load_config(dataset), seed=0)
    for first, repeated in zip(splits_of(prepared[dataset][0]), splits_of(again)):
        assert np.array_equal(first.indices, repeated.indices)
        assert np.array_equal(first.features, repeated.features)

    other_seed = prepared[dataset][1]
    assert not np.array_equal(other_seed.train.indices, again.train.indices)


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_seed_has_the_same_test_set(prepared, dataset):
    """Otherwise tuning on one seed's validation data would use another seed's test data."""
    assert np.array_equal(prepared[dataset][0].test.indices, prepared[dataset][1].test.indices)


def test_mnist_uses_its_official_test_set(prepared):
    assert np.array_equal(prepared["mnist"][0].test.indices, np.arange(60_000, 70_000))


def test_duplicated_iris_flower_is_not_in_the_test_set(prepared):
    assert not np.isin([101, 142], prepared["iris"][0].test.indices).any()


def test_split_larger_than_the_dataset_is_an_error():
    config = replace(load_config("iris"), validation_size=130)

    with pytest.raises(ValueError, match="iris.*no training data.*150"):
        prepare_dataset(config, seed=0)


def test_missing_test_size_is_an_error_without_an_official_test_set():
    config = replace(load_config("iris"), test_size=None)

    with pytest.raises(ValueError, match="iris.*test_size"):
        prepare_dataset(config, seed=0)


def test_test_size_is_an_error_with_an_official_test_set():
    config = replace(load_config("mnist"), test_size=0.2)

    with pytest.raises(ValueError, match="mnist.*test_size"):
        prepare_dataset(config, seed=0)


# --- Scaling and missing values ---

def test_standardize_uses_training_mean_and_deviation():
    train, other = standardize(np.array([[0.0], [2.0]]), np.array([[3.0]]))

    assert train.tolist() == [[-1.0], [1.0]]  # mean 1, standard deviation 1
    assert other.tolist() == [[2.0]]


def test_missing_values_become_the_training_median():
    # Median 0. After filling: [0, 0, 6, 0], with mean 1.5 and variance 6.75.
    train, other = standardize(np.array([[0.0], [0.0], [6.0], [np.nan]]), np.array([[np.nan]]))

    filled = (0 - 1.5) / np.sqrt(6.75)
    assert train[3, 0] == pytest.approx(filled)
    assert other[0, 0] == pytest.approx(filled)


@pytest.mark.parametrize("column", [[5.0, 5.0], [np.nan, np.nan]], ids=["constant", "all missing"])
def test_feature_without_information_becomes_zero(column):
    train, other = standardize(np.array(column).reshape(2, 1), np.array([[column[0]]]))

    assert train.tolist() == [[0.0], [0.0]]
    assert other.tolist() == [[0.0]]


@pytest.mark.parametrize("dataset", ["iris", "breast_cancer"])
def test_training_features_are_standardized(prepared, dataset):
    features = prepared[dataset][0].train.features.astype(np.float64)

    assert features.mean(axis=0) == pytest.approx(0, abs=1e-6)
    assert features.std(axis=0) == pytest.approx(1, abs=1e-6)


def test_scaling_never_sees_validation_or_test_data(monkeypatch, prepared):
    raw = load_raw_dataset("iris")
    original = prepared["iris"][0]
    features = raw.features.copy()
    features[original.validation.indices] = 1e6
    features[original.test.indices] = -1e6
    monkeypatch.setattr(
        "src.preprocessing.pipeline.load_raw_dataset", lambda _: replace(raw, features=features)
    )

    changed = prepare_dataset(load_config("iris"), seed=0)

    assert np.array_equal(changed.train.features, original.train.features)
    assert not np.array_equal(changed.test.features, original.test.features)


def test_pixels_are_scaled_to_the_range_0_to_1(prepared):
    assert scale_pixels(np.array([[0, 51, 255]], dtype=np.uint8)).tolist() == [[0.0, np.float32(0.2), 1.0]]

    features = prepared["mnist"][0].train.features
    assert (features.min(), features.max()) == (0.0, 1.0)


# --- Targets and types ---

def test_several_classes_are_one_hot_encoded():
    assert encode_targets(np.array([2, 0]), class_count=3).tolist() == [[0, 0, 1], [1, 0, 0]]


def test_two_classes_use_a_single_column():
    assert encode_targets(np.array([1, 0]), class_count=2).tolist() == [[1], [0]]


@pytest.mark.parametrize(
    ("dataset", "inputs", "outputs"), [("iris", 4, 3), ("breast_cancer", 30, 1), ("mnist", 784, 10)]
)
def test_arrays_have_the_shapes_and_types_every_framework_expects(prepared, dataset, inputs, outputs):
    for split in splits_of(prepared[dataset][0]):
        assert split.features.shape[1:] == (inputs,)
        assert split.targets.shape == (len(split.features), outputs)
        assert (split.features.dtype, split.targets.dtype, split.labels.dtype) == (
            np.float32, np.float32, np.int64
        )
        assert np.isfinite(split.features).all()


# --- Batches ---

def test_each_epoch_uses_every_sample_once():
    batches = make_batches(sample_count=90, batch_size=16, epochs=3, seed=0)

    assert len(batches) == 3
    for epoch in batches:
        assert [len(batch) for batch in epoch] == [16, 16, 16, 16, 16, 10]
        assert np.array_equal(np.sort(np.concatenate(epoch)), np.arange(90))


def test_batch_size_that_divides_evenly_leaves_no_empty_batch():
    (epoch,) = make_batches(sample_count=32, batch_size=16, epochs=1, seed=0)

    assert [len(batch) for batch in epoch] == [16, 16]


def test_batch_larger_than_the_data_gives_one_batch():
    (epoch,) = make_batches(sample_count=5, batch_size=16, epochs=1, seed=0)

    assert [len(batch) for batch in epoch] == [5]


def test_batch_order_changes_by_epoch_and_depends_only_on_the_seed():
    def order(seed):
        return [np.concatenate(epoch).tolist() for epoch in make_batches(90, 16, 2, seed)]

    assert order(0) == order(0)
    assert order(0) != order(1)
    assert order(0)[0] != order(0)[1]
