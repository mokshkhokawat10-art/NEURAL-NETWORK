"""Thread limits, GPU visibility and seeds must take effect in every framework.

These settings are fixed when a library is first imported, so each framework is
probed in a fresh process, exactly as in a real run.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.runtime import FRAMEWORKS, configure_process, describe_framework

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# For each framework: `draw` returns random numbers, `multiply` keeps the CPU busy.
FRAMEWORK_CODE = {
    "numpy": """
import numpy
matrix = numpy.ones((1500, 1500), dtype="float32")
draw = lambda: numpy.random.rand(3).tolist()
multiply = lambda: matrix @ matrix
""",
    "tensorflow": """
import tensorflow
matrix = tensorflow.ones((1500, 1500))
draw = lambda: tensorflow.random.uniform([3]).numpy().tolist()
multiply = lambda: tensorflow.linalg.matmul(matrix, matrix).numpy()
""",
    "keras": """
import keras
matrix = keras.ops.ones((1500, 1500))
draw = lambda: keras.random.uniform([3]).numpy().tolist()
multiply = lambda: keras.ops.matmul(matrix, matrix).numpy()
""",
    "torch": """
import torch
matrix = torch.ones((1500, 1500))
draw = lambda: torch.rand(3).tolist()
multiply = lambda: matrix @ matrix
""",
}

PROBE = """
import json, time
from src.runtime import configure_process, describe_framework, set_seeds
configure_process(threads=1, use_gpu={use_gpu})
{framework_code}

def draw_with(seed):
    set_seeds(seed)
    return draw()

multiply()  # the first call includes one-off setup
cpu, wall = time.process_time(), time.perf_counter()
while time.perf_counter() - wall < 1:
    multiply()
cores_used = (time.process_time() - cpu) / (time.perf_counter() - wall)

print(json.dumps(dict(
    describe_framework("{framework}"),
    cores_used=cores_used,
    draws=[draw_with(7), draw_with(7), draw_with(8)],
)))
"""


def start_python(*arguments):
    return subprocess.Popen(
        [sys.executable, *arguments],
        cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def start_probe(framework, use_gpu=False):
    return start_python("-c", PROBE.format(
        framework=framework, framework_code=FRAMEWORK_CODE[framework], use_gpu=use_gpu
    ))


def read_output(process):
    output, errors = process.communicate(timeout=110)
    assert process.returncode == 0, errors
    return output


@pytest.fixture(scope="module")
def outputs():
    """Output of every process these tests need, all started together to save time."""
    running = {name: start_probe(name) for name in FRAMEWORKS}
    running["torch with GPU"] = start_probe("torch", use_gpu=True)
    running["report"] = start_python("-m", "src.runtime")
    return {name: read_output(process) for name, process in running.items()}


@pytest.fixture(scope="module")
def probes(outputs):
    """What each framework reported about itself."""
    return {
        name: json.loads(output.splitlines()[-1])
        for name, output in outputs.items() if name != "report"
    }


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_thread_limit_takes_effect(probes, framework):
    assert probes[framework]["cores_used"] < 1.5


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_same_seed_repeats_random_numbers(probes, framework):
    first, repeated, other_seed = probes[framework]["draws"]

    assert first == repeated
    assert first != other_seed


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_gpu_is_hidden_by_default(probes, framework):
    assert probes[framework]["devices"] == ["CPU"]


@pytest.mark.gpu
def test_gpu_is_reported_when_allowed(probes):
    result = probes["torch with GPU"]
    if shutil.which("nvidia-smi") is None or "+cu" not in result["version"]:
        pytest.skip("needs an NVIDIA GPU and a CUDA build of PyTorch")

    assert len(result["devices"]) > 1


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_version_matches_requirements(probes, framework):
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    installed = probes[framework]["version"].split("+")[0]  # drop a build tag such as +cu132

    assert f"{framework}=={installed}" in requirements


def test_report_lists_every_framework(outputs, probes):
    for framework in FRAMEWORKS:
        assert f"{framework:<12}{probes[framework]['version']}" in outputs["report"]


def test_configuring_too_late_is_an_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", object())

    with pytest.raises(RuntimeError, match="before numpy"):
        configure_process(threads=1)


def test_unknown_framework_is_rejected():
    with pytest.raises(ValueError, match="'jax'"):
        describe_framework("jax")
