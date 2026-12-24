"""Process setup: CPU threads, GPU visibility, seeds, and the devices really found.

Run `python -m src.runtime` to check the installation.
"""

import os
import platform
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

FRAMEWORKS = ("numpy", "tensorflow", "keras", "torch")

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",  # PyTorch, and any library built on OpenMP
    "OPENBLAS_NUM_THREADS",  # NumPy
    "MKL_NUM_THREADS",  # PyTorch, and NumPy builds that use Intel MKL
    "TF_NUM_INTRAOP_THREADS",  # TensorFlow, within one operation
    "TF_NUM_INTEROP_THREADS",  # TensorFlow, across operations
)


def configure_process(threads: int, use_gpu: bool = False) -> None:
    """Give every framework the same number of CPU threads, and hide the GPU unless allowed.

    Libraries read these settings once, when first imported. Calling this later
    would silently have no effect, so it raises RuntimeError instead.
    """
    for framework in FRAMEWORKS:
        if framework in sys.modules:
            raise RuntimeError(f"configure_process must be called before {framework} is imported")

    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(threads)
    os.environ["KERAS_BACKEND"] = "tensorflow"
    if not use_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy and whichever frameworks are already imported."""
    import numpy

    random.seed(seed)
    numpy.random.seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)
    if "tensorflow" in sys.modules:
        sys.modules["tensorflow"].random.set_seed(seed)
    if "keras" in sys.modules:
        # Keras keeps its own generator, which the calls above do not reset.
        sys.modules["keras"].utils.set_random_seed(seed)


def describe_framework(framework: str) -> dict:
    """Import a framework and return its version and the devices it can use."""
    if framework not in FRAMEWORKS:
        raise ValueError(f"Unknown framework {framework!r}. Expected one of: {', '.join(FRAMEWORKS)}")

    module = import_module(framework)
    gpus = []
    if framework == "torch":
        gpus = _find_torch_gpus()
    elif framework in ("tensorflow", "keras"):
        gpus = _find_tensorflow_gpus()
    return {"version": module.__version__, "devices": ["CPU", *gpus]}


def _find_torch_gpus() -> list[str]:
    import torch

    names = []
    for index in range(torch.cuda.device_count()):
        # A listed GPU can still be unsupported by this build; computing on it settles that.
        torch.ones(1, device=f"cuda:{index}").add(1).item()
        names.append(torch.cuda.get_device_name(index))
    return names


def _find_tensorflow_gpus() -> list[str]:
    import tensorflow

    return [
        tensorflow.config.experimental.get_device_details(gpu).get("device_name", gpu.name)
        for gpu in tensorflow.config.list_physical_devices("GPU")
    ]


def main() -> None:
    """Print each framework's version and devices, loading each one in its own process."""
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}, "
          f"{os.cpu_count()} logical CPU cores")
    with ProcessPoolExecutor(max_workers=len(FRAMEWORKS), max_tasks_per_child=1) as pool:
        for framework, found in zip(FRAMEWORKS, pool.map(describe_framework, FRAMEWORKS)):
            print(f"{framework:<12}{found['version']:<16}{', '.join(found['devices'])}")


if __name__ == "__main__":
    main()
