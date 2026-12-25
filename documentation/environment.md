# Environment and configuration

## Setup

Requires Python 3.13. Run from the project directory in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Only with an NVIDIA GPU: installs the CUDA 13.2 build of PyTorch.
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132

pip install -r requirements.txt
```

On Windows, `requirements.txt` alone installs the CPU build of PyTorch, which is
all the main comparison needs.

## Check the installation

```powershell
python -m src.runtime    # versions, and the devices each framework really finds
python -m pytest         # the full test suite
```

The first test run downloads MNIST (11.5 MB) into `data/`. See
[datasets.md](datasets.md).

Two tests need an NVIDIA GPU and are skipped without one. `python -m pytest -m "not gpu"`
leaves them out completely. GitHub Actions runs the tests this way, on Windows with
Python 3.13. See `.github/workflows/tests.yml`.

## Dependencies

`requirements.txt` pins the direct dependencies:

| Package | Version | Used for |
|---|---|---|
| numpy | 2.5.5 | The from-scratch network, and arrays shared by all implementations |
| pandas | 3.1.2 | Results tables |
| scikit-learn | 1.10.0 | Iris and Breast Cancer data, splitting, scaling, metrics. Never its neural networks |
| tensorflow | 2.22.1 | Low-level implementation, and the engine behind Keras |
| keras | 3.16.0 | Keras implementation |
| torch | 2.16.0 | PyTorch implementation |
| matplotlib | 3.11.2 | Figures |
| seaborn | 0.13.2 | Confusion matrices and comparison figures |
| psutil | 7.2.2 | Memory use. Python has no built-in way to read it on Windows |
| pytest | 9.2.0 | Tests |
| notebook | 7.7.0 | Notebooks |

## Runtime settings

`src/runtime.py` makes runs comparable. Libraries read most of these settings
once, when first imported, so `configure_process` must run before any framework
is loaded. It raises an error if called too late, because the settings would
otherwise be ignored without warning.

| Setting | How | Why |
|---|---|---|
| CPU threads | `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS` | Each library otherwise picks its own number, which would distort timings |
| GPU hidden | `CUDA_VISIBLE_DEVICES=-1` | The main comparison is CPU-only. GPU runs must ask for the GPU explicitly |
| Keras engine | `KERAS_BACKEND=tensorflow` | Keras can also run on PyTorch, and a user's own Keras settings could select it |
| Seeds | `set_seeds` | Seeds Python, NumPy and each loaded framework. Keras has its own generator and is seeded separately |

Seeds alone cannot make the four implementations match, because each library
turns the same seed into different numbers. Initial weights and batch order are
therefore generated once and passed to all four, as described in
[architecture.md](architecture.md).

A GPU is reported only after PyTorch completes a calculation on it. Being listed
is not enough, since the installed build may not support it.

## Experiment settings

Each dataset has one file in `config/`, read by `src/config.py`:

| Setting | Iris | Breast Cancer | MNIST |
|---|---|---|---|
| `seeds` | 0–4 | 0–4 | 0–2 |
| `threads` | 4 | 4 | 4 |
| `validation_size` | 0.2 | 0.2 | 10,000 samples |
| `test_size` | 0.2 | 0.2 | not set: official test set |
| `scaling` | standardize | standardize | divide by 255 |
| `hidden_layers` | 16 | 16 | 128, 64 |
| `epochs` | 150 | 28 | 23 |
| `batch_size` | 32 | 64 | 128 |
| `learning_rate` | 0.3 | 0.3 | 0.1 |

Epochs, batch size and learning rate were chosen on validation data. See
[numpy_network.md](numpy_network.md).

A missing, misspelled or invalid setting stops the program with a message naming
the file and the setting, for example:

```
iris.toml: epochs must be a whole number of at least 1
```

## Verified on the development machine

Checked on 24 December 2026: Windows 11, Intel Core i5-12500H (16 logical cores),
16 GB memory, NVIDIA GeForce RTX 2050 (4 GB).

Output of `python -m src.runtime`:

```
Python 3.13.7 on Windows 11, 16 logical CPU cores
numpy       2.5.5           CPU
tensorflow  2.22.1          CPU
keras       3.16.0          CPU
torch       2.16.0+cu132    CPU, NVIDIA GeForce RTX 2050
```

CPU cores used during repeated 1500×1500 matrix multiplication, measured as
processor time divided by elapsed time:

| Framework | Limit of 4 threads | No limit |
|---|---|---|
| NumPy | 3.61 | 10.68 |
| TensorFlow | 3.20 | 9.85 |
| Keras | 3.17 | 8.74 |
| PyTorch | 3.95 | 11.39 |

The limit works in all four, and without it they would use different amounts of
the processor. These are single measurements, meant only to confirm the setting.

TensorFlow prints two messages that are expected here: GPU support is not
available on native Windows, and its oneDNN routines can cause small rounding
differences. The second is one reason the implementations are compared within a
tolerance and not bit for bit.
