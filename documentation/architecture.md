# Architecture and technical design

Approved on 24 December 2026, before any code was written, and kept up to date since. All
phases in the [roadmap](#10-roadmap) are complete.

## 1. Purpose

Build the same dense neural network four times and compare the results:

| Implementation | What it shows |
|---|---|
| NumPy | Every equation written by hand: forward pass, losses, backpropagation, gradient descent |
| TensorFlow (low-level) | The same training loop, with gradients from `tf.GradientTape` |
| Keras | The same network, with training handled by `compile` and `fit` |
| PyTorch | The same network as a custom `nn.Module`, with explicit loops and autograd |

The project has to explain the mathematics as well as run it, and any
difference it reports between implementations must come from the
implementation, not from a different experimental setup.

**Out of scope:** convolutional networks, hyperparameter search beyond a small grid,
deployment.

## 2. Alternatives considered

**Platform.** TensorFlow has had no GPU support on native Windows since version
2.10; PyTorch still has it.

| Option | Trade-off | Decision |
|---|---|---|
| Native Windows, CPU comparison, separate PyTorch GPU run | Simple setup and a like-for-like comparison; no TensorFlow GPU figures | **Chosen** |
| WSL2 with GPU for all frameworks | Adds TensorFlow GPU figures, but also a second environment to maintain, for networks too small to gain much from a GPU | Rejected |

**Code organization.**

| Option | Trade-off | Decision |
|---|---|---|
| Four implementations behind one small shared contract | One experiment runner serves all four, and they can be tested against each other | **Chosen** |
| Four standalone scripts | Easy to read one at a time, but data handling and metrics are written four times and drift apart | Rejected |
| One abstract base class holding the training loop | Least code, but hides the loops this project exists to show | Rejected |

## 3. Directory structure

```
├── main.py               commands: train, evaluate, benchmark, compare
├── config/               iris.toml, breast_cancer.toml, mnist.toml
├── data/                 MNIST cache (not committed)
├── src/
│   ├── config.py         load and validate settings
│   ├── runtime.py        seeds, threads, device detection
│   ├── preprocessing/    loaders.py, pipeline.py
│   ├── neural_network/   perceptron.py, layers.py, activations.py, losses.py,
│   │                     optimizers.py, backpropagation.py, model.py
│   ├── tensorflow_keras/ tensorflow_model.py, keras_model.py
│   ├── pytorch/          model.py, training.py
│   ├── evaluation/       metrics.py, profiling.py
│   └── visualization/    architecture.py, curves.py, comparison.py, predictions.py
├── experiments/          run_single.py, select_settings.py, check_agreement.py,
│                         evaluate.py, benchmark.py, data_loading.py, compare.py,
│                         figures.py
├── tests/
├── notebooks/            README.md (index), foundations, then one per implementation
├── results/
│   ├── <dataset>/<implementation>/   training, test and benchmark records
│   ├── architecture/                 network diagrams
│   ├── agreement/, comparison/       CPU comparison
│   └── gpu/                          PyTorch GPU benchmark, kept separate
├── documentation/
├── .github/workflows/    tests on GitHub Actions, without a GPU
├── pytest.ini
├── requirements.txt
├── LICENSE               MIT, for the source code only
└── README.md
```

The repository contains no empty placeholders.

## 4. Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Read one TOML file per dataset, reject invalid settings |
| `runtime.py` | Seeds, CPU threads, GPU visibility, reporting the devices actually found |
| `preprocessing` | Load, split, impute, scale, encode. Every statistic is fitted on training data only |
| `neural_network` | NumPy only. Each layer owns its forward and backward pass; `backpropagation.py` runs the reverse pass and checks gradients numerically |
| `tensorflow_keras` | The low-level TensorFlow and the Keras implementations. Keras is shown with both the Sequential and Functional APIs |
| `pytorch` | A custom `nn.Module` with explicit training and validation loops |
| `evaluation` | Accuracy, precision, recall, F1, confusion matrix, timing, memory, machine description |
| `visualization` | Every figure, written to `results/` |
| `experiments` | One isolated training, test evaluation or benchmark; the choice of settings on validation data; agreement with the NumPy network; the full comparison; diagrams and example predictions |

**Independence.** No implementation imports another. The runner in
`experiments/` is the only place that knows about all four. It creates the data,
the initial parameters and the batch order, then passes the same arrays to
whichever implementation it is running.

## 5. Shared contract

Each implementation provides the same operations:

| Operation | Receives | Returns |
|---|---|---|
| Create | Initial parameters, output type, learning rate | A model |
| `fit` | Training data, validation data, batch order | Loss and accuracy per epoch |
| `compute_gradients` | One batch | Loss, logits and the gradient of every parameter |
| `predict_proba` | Features | Class probabilities as a NumPy array |
| `get_parameters` | Nothing | Current weights and biases as NumPy arrays |
| `save` / `load` | A path | Native format: `.npz`, TensorFlow checkpoint, `.keras`, `.pt` |

Initial parameters are a list with one `(weights, biases)` pair per layer, with
shapes `(inputs, units)` and `(units,)`.

## 6. What is held identical

| Item | Definition used by all four |
|---|---|
| Data split | One fixed test set per dataset. The seed divides the rest into training and validation. All splits are stratified |
| Hidden weights | He normal, $W \sim \mathcal{N}(0,\ 2/n_{in})$, suited to ReLU |
| Output weights | Glorot normal, $W \sim \mathcal{N}(0,\ 2/(n_{in}+n_{out}))$ |
| Biases | Zero |
| Batch order | One seeded permutation per epoch, cut into batches; a final short batch is kept |
| Hidden activation | $\mathrm{ReLU}(z)=\max(0,z)$, with derivative $0$ at $z=0$ |
| Output activation | Softmax for several classes, sigmoid for two |
| Loss | Cross-entropy averaged over the batch, computed from logits (below) |
| Optimizer | Plain mini-batch gradient descent, $\theta \leftarrow \theta - \eta \nabla_\theta L$. No momentum, weight decay or schedule |
| Precision | 32-bit floats. Numerical gradient checks use 64-bit |
| Reported training loss | Mean over the epoch's batches, weighted by batch size, as Keras reports it |
| Reported validation loss | One full pass at the end of each epoch |

**Losses.** For logits $z$, one-hot targets $y$, and batch size $B$:

```math
L_{\text{softmax}} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{k} y_{ik}\left(z_{ik} - \log\sum_j e^{z_{ij}}\right)
```

```math
L_{\text{sigmoid}} = \frac{1}{B}\sum_{i=1}^{B}\Big(\max(z_i,0) - z_i y_i + \log\!\big(1+e^{-|z_i|}\big)\Big)
```

Working from logits avoids $\log 0$ when a prediction saturates. In both cases
the gradient at the output reduces to the same expression, where $p$ is the
predicted probability:

```math
\frac{\partial L}{\partial z} = \frac{1}{B}\,(p - y)
```

The NumPy module also implements softmax, sigmoid and both cross-entropies as
separate steps, so the chain rule behind this shortcut can be seen and tested.
Mean squared error is implemented and gradient-checked too. It is demonstrated
on XOR and left out of the comparison, because cross-entropy is the better match
for classification.

**What cannot be identical.** Each library sums numbers in a different order and
uses its own CPU routines, so results agree closely but not bit for bit, and
small differences grow with the number of steps. The tests therefore compare
short runs within a tolerance. PyTorch stores weights as `(units, inputs)`, so
its copies are transposed.

## 7. Networks and data

| Dataset | Layers | Parameters | Train / validation / test |
|---|---|---|---|
| Iris | 4-16-3 | 131 | 60 / 20 / 20% |
| Breast Cancer Wisconsin (Diagnostic) | 30-16-1 | 513 | 60 / 20 / 20% |
| MNIST | 784-128-64-10 | 109,386 | 50,000 / 10,000 / 10,000 (official test set) |

A dense layer has $n_{in} n_{out} + n_{out}$ parameters. For Iris:
$(4\cdot16+16)+(16\cdot3+3)=131$.

Iris and Breast Cancer ship with scikit-learn. MNIST is downloaded once and
checked against a known SHA-256, so NumPy runs never load TensorFlow. None of the
three has missing values; imputation is implemented and tested on data with gaps
added.

## 8. Measurement rules

1. **CPU for the main comparison.** The GPU is hidden and every library gets the
   same number of threads. PyTorch GPU results go in a separate table.
2. **A fresh process per run**, so memory readings are clean and libraries cannot
   affect each other.
3. **Training time** covers `fit()` including validation. The start-up part, mainly
   building the graph, is also reported separately. Imports and data loading are not
   included.
4. **Memory** is the peak of the process during training, next to its level after
   imports and before training.
5. **Prediction time** is the median of repeated passes over the test set.
6. **Repeated seeds:** 5 for Iris and Breast Cancer, 3 for MNIST, reported as mean
   and standard deviation. The Iris test set has 30 flowers, so a single mistake
   moves accuracy by 3.3 points.
7. **The test set is used once**, after settings are chosen on validation data. It
   is the same for every seed. If it changed with the seed, one seed's validation
   data would contain another seed's test data, and shared settings would have been
   tuned on it.
8. **Every reported number comes from a file in `results/`.**

## 9. Configuration

Each dataset has one TOML file in `config/`. Python reads TOML natively, so this
adds no dependency. Input and output sizes come from the data and are not
repeated there. Learning rate, batch size and epochs were chosen on validation data
with the NumPy network, and all four implementations use the same values. See
[numpy_network.md](numpy_network.md).

## 10. Roadmap

| Phase | Done when |
|---|---|
| 0. Architecture | This document is approved and saved |
| 1. Environment | All frameworks import and the actual devices are reported |
| 2. Data | All three datasets load, with tests for leakage and repeatability |
| 3. NumPy | Gradient checks pass, and it learns XOR and Iris |
| 4. Low-level TensorFlow | Matches NumPy from the same starting weights; save and load work |
| 5. Keras and PyTorch | The same checks as Phase 4 |
| 6. Benchmark and comparison | Test scores, time and memory are recorded for every run. Tables and figures are generated from those records |
| 7. Documentation | README and full write-up; every number traces to a results file |

Each phase ends with one commit and adds its own page to `documentation/`.
