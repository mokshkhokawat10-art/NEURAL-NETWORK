"""Test metrics must be correct and must come from the recorded models.

While this code was developed the real test set had to stay untouched, so every
test here puts the validation data in its place.
"""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from sklearn import metrics as sklearn_metrics

from experiments.evaluate import evaluate_run
from experiments.run_single import IMPLEMENTATIONS, run
from src.config import load_config
from src.evaluation.metrics import classification_metrics, predict_classes
from src.preprocessing import pipeline


@pytest.fixture
def validation_as_test(monkeypatch):
    prepare = pipeline.prepare_dataset

    def prepare_without_test(config, seed):
        data = prepare(config, seed)
        return replace(data, test=data.validation)

    monkeypatch.setattr(pipeline, "prepare_dataset", prepare_without_test)


def fingerprints(directory):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()}


def test_metrics_of_a_small_example():
    labels, predicted = np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 0])
    result = classification_metrics(labels, predicted, ("cat", "dog"))

    assert result["confusion_matrix"] == [[2, 1], [1, 1]]  # rows are the true classes
    assert result["accuracy"] == pytest.approx(3 / 5)
    assert result["per_class"]["cat"] == pytest.approx({"precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3})
    assert result["per_class"]["dog"] == pytest.approx({"precision": 1 / 2, "recall": 1 / 2, "f1": 1 / 2})
    assert result["recall"] == pytest.approx((2 / 3 + 1 / 2) / 2)


@pytest.mark.parametrize("never_predicted", [None, 2])
def test_metrics_match_scikit_learn(never_predicted):
    generator = np.random.default_rng(0)
    labels, predicted = generator.integers(0, 4, 200), generator.integers(0, 4, 200)
    if never_predicted is not None:
        predicted[predicted == never_predicted] = 0
    result = classification_metrics(labels, predicted, ("a", "b", "c", "d"))
    precision, recall, f1, _ = sklearn_metrics.precision_recall_fscore_support(
        labels, predicted, average="macro", zero_division=0)

    assert result["confusion_matrix"] == sklearn_metrics.confusion_matrix(labels, predicted).tolist()
    assert (result["precision"], result["recall"], result["f1"]) == pytest.approx((precision, recall, f1))
    assert result["accuracy"] == pytest.approx(np.mean(labels == predicted))


def test_predicted_class_is_the_most_probable_one():
    assert predict_classes(np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]])).tolist() == [1, 0]
    assert predict_classes(np.array([[0.51], [0.49]])).tolist() == [1, 0]  # probability of class 1


@pytest.mark.parametrize("dataset", ["iris", "breast_cancer"])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_evaluation_scores_the_saved_model(validation_as_test, tmp_path, implementation, dataset):
    directory = run(replace(load_config(dataset), epochs=3), implementation, 0, tmp_path)
    recorded = json.loads((directory / "run.json").read_text(encoding="utf-8"))["final"]
    before = fingerprints(directory)
    path = evaluate_run(dataset, implementation, 0, tmp_path)
    result = json.loads(path.read_text(encoding="utf-8"))

    # The "test" data is the validation data here, so the recorded values must come back.
    assert result["loss"] == pytest.approx(recorded["validation_loss"])
    assert result["accuracy"] == pytest.approx(recorded["validation_accuracy"])
    assert result["samples"] == np.sum(result["confusion_matrix"])
    assert path == directory / "test.json"
    assert {name: value for name, value in fingerprints(directory).items() if name != "test.json"} == before


def test_a_model_that_does_not_belong_to_the_record_is_rejected(validation_as_test, tmp_path):
    config = replace(load_config("iris"), epochs=2)
    first, second = (run(config, "numpy", seed, tmp_path) for seed in (0, 1))
    (second / "model.npz").replace(first / "model.npz")

    with pytest.raises(ValueError, match="iris.*numpy.*seed 0.*does not reproduce"):
        evaluate_run("iris", "numpy", 0, tmp_path)
    assert not (first / "test.json").exists()


def test_a_missing_model_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="main.py train --dataset iris --implementation keras"):
        evaluate_run("iris", "keras", 0, tmp_path)
