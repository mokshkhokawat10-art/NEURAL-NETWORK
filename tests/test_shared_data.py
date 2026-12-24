"""All four frameworks must receive exactly the same data in the same order.

Real runs use one process per framework, so each framework here prepares the
data in its own process, loads every batch into its own tensors, and returns a
hash of what those tensors hold.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.preprocessing.loaders import load_raw_dataset
from src.runtime import FRAMEWORKS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("iris", "breast_cancer", "mnist")

# `to_tensor` converts an array, `take` selects rows, `to_array` converts back.
FRAMEWORK_CODE = {
    "numpy": """
to_tensor = to_array = lambda array: array
take = lambda tensor, rows: tensor[rows]
""",
    "tensorflow": """
import tensorflow
to_tensor = tensorflow.constant
take = lambda tensor, rows: tensorflow.gather(tensor, rows)
to_array = lambda tensor: tensor.numpy()
""",
    "keras": """
import keras
to_tensor = keras.ops.convert_to_tensor
take = lambda tensor, rows: keras.ops.take(tensor, rows, axis=0)
to_array = keras.ops.convert_to_numpy
""",
    "torch": """
import torch
to_tensor = torch.from_numpy
take = lambda tensor, rows: tensor[torch.from_numpy(rows)]
to_array = lambda tensor: tensor.numpy()
""",
}

PROBE = """
from src.runtime import configure_process
configure_process(threads=2)
import hashlib, json
import numpy as np
from src.config import load_config
from src.preprocessing.pipeline import make_batches, prepare_dataset
{framework_code}

def fingerprint(dataset, seed):
    config = load_config(dataset)
    data = prepare_dataset(config, seed)
    digest = hashlib.sha256()

    def add(tensor):
        array = np.ascontiguousarray(to_array(tensor))
        digest.update(f"{{array.dtype}}{{array.shape}}".encode())
        digest.update(array)

    features, targets = to_tensor(data.train.features), to_tensor(data.train.targets)
    for epoch in make_batches(len(data.train.features), config.batch_size, 2, seed):
        for rows in epoch:
            add(take(features, rows))
            add(take(targets, rows))
    for split in (data.validation, data.test):
        add(to_tensor(split.features))
        add(to_tensor(split.targets))
    return digest.hexdigest()

print(json.dumps({{name: [fingerprint(name, seed) for seed in (0, 1)] for name in {datasets}}}))
"""


@pytest.fixture(scope="module")
def fingerprints():
    load_raw_dataset("mnist")  # download once here, not in four processes at the same time
    running = {
        framework: subprocess.Popen(
            [sys.executable, "-c",
             PROBE.format(framework_code=FRAMEWORK_CODE[framework], datasets=DATASETS)],
            cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for framework in FRAMEWORKS
    }
    results = {}
    for framework, process in running.items():
        output, errors = process.communicate(timeout=110)
        assert process.returncode == 0, errors
        results[framework] = json.loads(output.splitlines()[-1])
    return results


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("framework", [name for name in FRAMEWORKS if name != "numpy"])
def test_framework_receives_the_same_batches_as_numpy(fingerprints, framework, dataset):
    assert fingerprints[framework][dataset] == fingerprints["numpy"][dataset]


@pytest.mark.parametrize("dataset", DATASETS)
def test_fingerprint_notices_a_different_seed(fingerprints, dataset):
    seed_0, seed_1 = fingerprints["numpy"][dataset]

    assert seed_0 != seed_1
