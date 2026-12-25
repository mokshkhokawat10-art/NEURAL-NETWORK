# Project showcase: one neural network, implemented four times

A dense neural network written from scratch in NumPy, with backpropagation derived by hand,
then rebuilt in low-level TensorFlow, Keras and PyTorch. All four implementations receive the
same data, starting weights, batch order and settings, so they can be verified against each
other and benchmarked fairly.

| | |
|---|---|
| **Implementations** | NumPy, low-level TensorFlow, Keras, PyTorch |
| **Datasets** | Iris, Breast Cancer Wisconsin (Diagnostic), MNIST |
| **Recorded runs** | 52 on the CPU, plus 13 PyTorch runs on a GPU |
| **Test accuracy** | 97.33% on Iris, 98.07% on Breast Cancer, 97.68% to 97.72% on MNIST |
| **Main finding** | The framework changes the speed, the memory use and the amount of code, but not what is learned |
| **Verification** | 333 test cases passing on the development machine (25 December 2026), and continuous integration on GitHub Actions without the GPU tests |

**Contents**

1. [Project overview and motivation](#1-project-overview-and-motivation)
2. [The problem this project addresses](#2-the-problem-this-project-addresses)
3. [Architecture and the four implementations](#3-architecture-and-the-four-implementations)
4. [Manual backpropagation](#4-manual-backpropagation)
5. [Datasets](#5-datasets)
6. [Benchmark method and results](#6-benchmark-method-and-results)
7. [CPU and GPU performance](#7-cpu-and-gpu-performance)
8. [Engineering challenges and solutions](#8-engineering-challenges-and-solutions)
9. [Technical concepts demonstrated](#9-technical-concepts-demonstrated)
10. [What sets this project apart](#10-what-sets-this-project-apart)

## 1. Project overview and motivation

Modern frameworks reduce the training of a neural network to a few calls. That is productive,
but it hides the forward pass, the chain rule, the parameter update and the numerical details
that decide whether training works.

This project makes those parts visible by building the same network at four levels of
abstraction:

| Implementation | What it shows |
|---|---|
| NumPy | Every equation written by hand: forward pass, losses, backpropagation, gradient descent |
| TensorFlow (low-level) | The same training loop, with gradients from `tf.GradientTape` |
| Keras | The same network, with training handled by `compile` and `fit` |
| PyTorch | A custom `nn.Module` with explicit loops and autograd |

It has two goals: to explain the mathematics as well as run it, and to make sure that any
reported difference between the implementations comes from the implementation itself, not from
a different experimental setup.

## 2. The problem this project addresses

**Is a hand-written network correct?** A wrong gradient often still trains, only worse, so a
falling loss proves little. The NumPy network is therefore checked against numerical gradients
and against two independent automatic differentiation systems.

**Is a framework comparison fair?** Separately written scripts usually differ in more than the
framework: random starting weights, shuffling, default settings, thread counts and what the
timer includes. Here, all of these are controlled, and one runner passes the same arrays to
every implementation.

**Can the reported numbers be trusted?** Figures copied into documentation by hand become
outdated. In this project, the result tables are generated from recorded runs, and tests fail
when the published tables or statements no longer match the records.

## 3. Architecture and the four implementations

### System design

```mermaid
flowchart LR
    S["Settings"] --> R["Runner: data, starting weights, batch order"]
    R --> N["NumPy"]
    R --> T["TensorFlow"]
    R --> K["Keras"]
    R --> P["PyTorch"]
    N --> O["Recorded results"]
    T --> O
    K --> O
    P --> O
    O --> F["Tables and figures"]
```

Each implementation provides the same small set of operations: create, `fit`,
`compute_gradients`, `predict_proba`, `get_parameters`, `save` and `load`. One experiment
runner can therefore serve all four, and any of them can be tested against another.

Two alternatives were considered and rejected:

- **Four standalone scripts** would repeat the data handling and metrics four times, and the
  copies would drift apart.
- **An abstract base class holding the training loop** would need the least code, but would
  hide the loops that the project exists to show.

No implementation imports another. Tests confirm this, and also train each one while the
other frameworks are reported as not installed. The one exception is Keras, which uses
TensorFlow as its engine.

### The networks

![The MNIST network: 784 inputs, hidden layers of 128 and 64 ReLU units, 10 softmax outputs](results/architecture/mnist.png)

| Dataset | Layers | Parameters | Output |
|---|---|---|---|
| Iris | 4-16-3 | 131 | Softmax |
| Breast Cancer | 30-16-1 | 513 | Sigmoid |
| MNIST | 784-128-64-10 | 109,386 | Softmax |

All networks use ReLU in the hidden layers, He initialization for hidden weights, Glorot
initialization for output weights, cross-entropy loss and plain mini-batch gradient descent.
Calculations are in 32-bit precision.

### The implementations side by side

| | NumPy | TensorFlow | Keras | PyTorch |
|---|---|---|---|---|
| **Layers** | Own `Dense` class | `tf.matmul` and `+` | `keras.layers.Dense` | `nn.Linear` in an own `nn.Module` |
| **Gradients** | Own backward pass | `tf.GradientTape` | Inside `fit()` | `loss.backward()` |
| **Update** | Own `GradientDescent` | `assign_sub` | `keras.optimizers.SGD` | `torch.optim.SGD` |
| **Training loop** | Own code | Own code | `fit()` | Own code |
| **Execution** | Step by step | Graph, built by `tf.function` | Graph, built by Keras | Step by step |
| **Saved as** | `.npz` | TensorFlow checkpoint | `.keras` | `.pt` |
| **Lines of code** | 207 | 110 | 110 | 125 |
| **Source** | [src/neural_network](src/neural_network) | [tensorflow_model.py](src/tensorflow_keras/tensorflow_model.py) | [keras_model.py](src/tensorflow_keras/keras_model.py) | [src/pytorch](src/pytorch) |

- **NumPy.** Every layer, activation and loss has a `forward()` and a `backward()`, so the
  parts can be combined freely. The same parts also solve XOR, which a single perceptron
  cannot.
- **TensorFlow.** Uses variables, matrix operations and its own update rule, and nothing from
  Keras. The batch size is left open in the graph, so the shorter last batch does not trigger
  a rebuild.
- **Keras.** Built with both the Sequential and the Functional API. A test confirms that the
  two train identically. A custom `PyDataset` feeds the shared batches to `fit()`.
- **PyTorch.** Explicit training and validation loops around a custom module. Saved models are
  loaded with `weights_only=True`, which accepts only tensors and plain values, never code.

[framework_differences.md](documentation/framework_differences.md) shows the same training
step in all four.

## 4. Manual backpropagation

Training needs the gradient of the loss with respect to every weight and bias.
Backpropagation computes all of them in one reverse pass, by applying the chain rule layer by
layer.

One row of $A^{(0)}$ is one sample, and a batch has $B$ of them. $P$ holds the predicted
probabilities, $Y$ the targets, and $\odot$ multiplies entry by entry.

**1. Forward pass.** Each layer takes a weighted sum, adds a bias and applies ReLU:

```math
Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)}, \qquad A^{(l)} = \max\big(0, Z^{(l)}\big)
```

**2. Error at the output.** Softmax with categorical cross-entropy, and sigmoid with binary
cross-entropy, both reduce to the same expression, because the derivatives cancel:

```math
\delta^{(L)} = \frac{1}{B} (P - Y)
```

**3. Gradients of a layer.** The error signal of a layer directly gives its gradients:

```math
\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \big(A^{(l-1)}\big)^{\top} \delta^{(l)}, \qquad \frac{\partial \mathcal{L}}{\partial b^{(l)}} = \sum_{i=1}^{B} \delta^{(l)}_i
```

**4. Passing the error back.** The error moves through the weights, and then through the
derivative of ReLU:

```math
\delta^{(l-1)} = \Big( \delta^{(l)} \big(W^{(l)}\big)^{\top} \Big) \odot \mathrm{ReLU}'\big(Z^{(l-1)}\big)
```

**5. Update.** Every parameter takes a small step against its gradient, with learning rate
$\eta$:

```math
W^{(l)} \leftarrow W^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial W^{(l)}}, \qquad b^{(l)} \leftarrow b^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial b^{(l)}}
```

The code follows the equations closely. These are the methods from
[layers.py](src/neural_network/layers.py) and
[backpropagation.py](src/neural_network/backpropagation.py), without their docstrings:

```python
# Dense layer
def backward(self, gradient):
    self.weight_gradient = self._inputs.T @ gradient
    self.bias_gradient = gradient.sum(axis=0)
    return gradient @ self.weights.T

# Whole network
def backward_pass(layers, gradient):
    for layer in reversed(layers):
        gradient = layer.backward(gradient)
    return gradient
```

### How correctness was established

| Check | Result |
|---|---|
| Numerical gradients, 64-bit, each activation and loss | Relative difference below $10^{-7}$ |
| Numerical gradients, 64-bit, every weight matrix, bias vector and input of complete networks | Relative difference below $10^{-6}$ |
| Gradients from TensorFlow, Keras and PyTorch, 32-bit, all datasets and seeds | Largest relative difference $1.2\cdot10^{-5}$, on Breast Cancer, where rounding alone causes up to $3.1\cdot10^{-5}$ ([how this was measured](#8-engineering-challenges-and-solutions)) |
| A worked example calculated by hand | Reproduced by a test |
| Six deliberate errors, such as a missing ReLU derivative, introduced in a temporary copy | All six caught by the tests, as recorded in [numpy_network.md](documentation/numpy_network.md#how-correctness-was-checked) |

[mathematics.md](documentation/mathematics.md) contains the full derivation and the worked
example.

## 5. Datasets

| | Iris | Breast Cancer Wisconsin (Diagnostic) | MNIST |
|---|---|---|---|
| **Task** | 3 species from 4 flower measurements | Malignant or benign from 30 measurements of cell nuclei | 10 digits from 28×28 pixels |
| **Samples** | 150 | 569 | 70,000 |
| **Training / validation / test** | 90 / 30 / 30 | 341 / 114 / 114 | 50,000 / 10,000 / 10,000 |
| **Scaling** | Standardized | Standardized | Divided by 255 |
| **Always guessing the most common class** | 33.3% | 63.2% | 11.4% |
| **Epochs, batch size, learning rate** | 150, 32, 0.3 | 28, 64, 0.3 | 23, 128, 0.1 |

- **Splits** are stratified, and every seed shares the same test set.
- **No leakage:** medians, means and standard deviations come from training data only. A test
  replaces the validation and test data with extreme values and confirms that the training
  data does not change.
- **Integrity:** MNIST is downloaded once and checked against a SHA-256 checksum on every
  load.
- **Settings** were chosen on validation data. The test set was used only after all settings
  were fixed.

Sources, credits and licenses are listed in
[datasets.md](documentation/datasets.md#credits-and-licenses).

## 6. Benchmark method and results

The values in sections 6 and 7 are copied from [comparison.md](documentation/comparison.md),
where the tables are generated from the recorded runs.

### Method

- **Runs:** four implementations on three datasets, with 5 seeds each for Iris and Breast
  Cancer and 3 for MNIST. Results are the mean ± standard deviation over the seeds.
- **Isolation:** every run has its own process, 4 processor threads and no GPU. Runs never
  overlap, and the implementations take turns going first.
- **Same work:** before timing, each process repeats the recorded training as a warm-up. A
  test confirms that all repetitions matched the records exactly.
- **Training time** covers everything `fit()` does, including validation after every epoch. It
  excludes loading the framework and the data.
- **Prediction time** is the median of repeated passes over the whole test set.
- **Memory** is the physical memory of the whole process, read every 2 ms.
- **Machine:** Intel Core i5-12500H laptop with 15.7 GB of memory, Windows 11, Python 3.13.7,
  NumPy 2.5.5, TensorFlow 2.22.1, Keras 3.16.0, PyTorch 2.16.0.

### Accuracy on the test set

| Implementation | Iris | Breast Cancer | MNIST |
| --- | --- | --- | --- |
| NumPy | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.70 ± 0.12% |
| TensorFlow | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.72 ± 0.15% |
| Keras | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.68 ± 0.13% |
| PyTorch | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.71 ± 0.10% |

On Iris and Breast Cancer, the four confusion matrices are identical in every run. On MNIST,
the means differ by 0.04 percentage points at most, which is less than the spread between
seeds. The differences are not evidence that one implementation learns better.

### Training time

| Implementation | Iris | Breast Cancer | MNIST |
| --- | --- | --- | --- |
| NumPy | 0.037 ± 0.004 s | 0.013 ± 0.000 s | 9.411 ± 0.184 s |
| TensorFlow | 0.646 ± 0.104 s | 0.272 ± 0.010 s | 21.222 ± 1.122 s |
| Keras | 7.850 ± 0.966 s | 1.745 ± 0.154 s | 21.967 ± 3.203 s |
| PyTorch | 0.305 ± 0.096 s | 0.086 ± 0.024 s | 9.255 ± 0.596 s |

- **Small datasets:** NumPy is fastest, because the calculation takes almost no time and the
  fixed costs of a framework dominate.
- **MNIST:** NumPy and PyTorch differ by less than the spread between runs. TensorFlow and
  Keras take 2.3 times as long. The reason was not examined.
- NumPy hands its matrix multiplications to OpenBLAS, a compiled library that uses the same 4
  threads. "From scratch" does not mean slow Python loops here.

### Prediction time and memory

Prediction time is for the whole test set, which is 10,000 images for MNIST. Memory is the
peak during training on MNIST.

| Implementation | Prediction, Iris | Prediction, Breast Cancer | Prediction, MNIST | Peak memory, MNIST |
| --- | --- | --- | --- | --- |
| NumPy | 0.025 ± 0.003 ms | 0.022 ± 0.000 ms | 17.689 ± 1.143 ms | 422 ± 0 MB |
| TensorFlow | 0.693 ± 0.192 ms | 0.360 ± 0.023 ms | 18.720 ± 0.098 ms | 866 ± 0 MB |
| Keras | 2.000 ± 0.252 ms | 1.409 ± 0.033 ms | 21.529 ± 0.703 ms | 764 ± 1 MB |
| PyTorch | 0.081 ± 0.023 ms | 0.055 ± 0.007 ms | 10.061 ± 0.092 ms | 921 ± 1 MB |

PyTorch predicts 10,000 images 1.8 times as fast as NumPy. NumPy needs the least memory,
mainly because loading a framework alone takes about 300 MB (TensorFlow, Keras) or 420 MB
(PyTorch, build with GPU support) more than loading NumPy.

![Accuracy, training time, prediction time and memory for all datasets](results/comparison/dashboard.png)

### Learning curves and predictions

![Loss and accuracy of the NumPy network on MNIST](results/mnist/numpy/learning_curves.png)

The NumPy network on MNIST. Training accuracy ends about 2 points above validation accuracy,
which is mild overfitting.

![Test images with the predictions of the NumPy network, including its most confident mistakes](results/mnist/numpy/predictions.png)

The first ten test images, and the ten mistakes in which the network was most confident.
Digits from MNIST by Yann LeCun and Corinna Cortes,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), enlarged and captioned.

### Limits of these results

- All times come from one laptop on one evening, with other programs running. They compare
  these implementations with each other and do not rank the frameworks in general.
- Three or five seeds give only a rough standard deviation.
- The networks and batches are small. Faster options such as XLA, `tf.data` or `torch.compile`
  were not used, so the times do not show what each framework can reach.
- The Iris test set has 30 flowers, so one mistake costs 3.3 percentage points.
- The Breast Cancer network is a teaching example, not a medical tool. It misses one or two of
  the 42 malignant tumors in the test set, depending on the seed.

[comparison.md](documentation/comparison.md) has the complete tables, including precision,
recall, F1, loss, start-up time and loading time.

## 7. CPU and GPU performance

A separate benchmark ran the PyTorch network on an NVIDIA GeForce RTX 2050 with 4 GB of
memory. TensorFlow and Keras are missing because TensorFlow does not support GPUs on native
Windows.

**Training, time per epoch**

| Dataset | PyTorch on the CPU | PyTorch on the GPU | The GPU is |
| --- | --- | --- | --- |
| Iris | 2.035 ± 0.640 ms | 6.710 ± 1.489 ms | 3.3 times slower |
| Breast Cancer | 3.084 ± 0.847 ms | 11.872 ± 0.359 ms | 3.8 times slower |
| MNIST | 402.839 ± 25.977 ms | 939.377 ± 80.490 ms | 2.3 times slower |

**Prediction, whole test set**

| Dataset | PyTorch on the CPU | PyTorch on the GPU | The GPU is |
| --- | --- | --- | --- |
| Iris | 0.081 ± 0.023 ms | 0.218 ± 0.024 ms | 2.7 times slower |
| Breast Cancer | 0.055 ± 0.007 ms | 0.221 ± 0.001 ms | 4.0 times slower |
| MNIST | 10.061 ± 0.092 ms | 7.288 ± 0.623 ms | 1.4 times faster |

![PyTorch on the CPU and on the GPU](results/gpu/cpu_vs_gpu.png)

**Training is slower on the GPU for all three datasets.** Every batch is a small piece of work
with fixed costs: starting the calculation, sending the row numbers of the batch, and waiting
for the loss and the number of correct answers. MNIST pays these costs 391 times per epoch.
This explanation follows from what the training loop does. The costs were not measured one by
one.

**Predicting 10,000 images at once is faster on the GPU**, including copying the images there
and the results back. One large calculation pays the fixed costs only once.

Larger batches or networks should suit the GPU better, but would be a different experiment.
The GPU was also in use by other programs, with a load of 55% before the start, so an idle one
may be faster.

## 8. Engineering challenges and solutions

**Giving four frameworks the same starting point.** The same seed produces different random
numbers in each library, so seeding alone cannot make the runs comparable. Starting weights
and batch order are generated once and passed to all four. A test loads two epochs of batches
into each framework in separate processes and hashes the contents. The hashes match for all
three datasets and two seeds.

**Telling rounding error from a real bug.** The libraries add numbers in different orders, so
results never match bit for bit. To find out how much difference is acceptable, the project
includes a control: the NumPy network trained again after changing its starting weights by
about $10^{-7}$, the precision of a 32-bit number. On MNIST, the validation loss of the
frameworks differs from NumPy by up to 5.2% in some epoch, and that of the control by up to
4.4%. Rounding alone can therefore cause a drift of this size.

**Explaining an outlier.** On Iris, the validation loss of TensorFlow and Keras stayed within a
relative difference of $10^{-6}$ from NumPy for four of the five seeds, but reached
$2.1\cdot10^{-4}$ for the fifth. In TensorFlow, this was traced to a single update, number 149.
One hidden unit had an input of $+1.8\cdot10^{-7}$ in NumPy and $-0.6\cdot10^{-7}$ in
TensorFlow, so ReLU was on in one network and off in the other. Neither is wrong.

**Finding a silent error in the batch order.** Keras 3.16 calls `on_epoch_end()` once before
the first epoch. Code that uses it to move to the next epoch's batches skips the first epoch's
order. Training still works, only on the wrong batches. The comparison with NumPy exposed
this. The data feed therefore keeps one list with the batches of all epochs and does not count
epochs.

**Avoiding mistakes that raise no error.** Some framework conventions can change the results
without a warning. Keras's binary accuracy compares with 0.5, although the network returns
logits, where the boundary is 0. PyTorch stores weights transposed, and in a layer with as many
units as inputs, forgetting this raises no error. Each case is handled explicitly and
documented.

**Keeping test data out of the settings.** If each seed drew its own test set, one seed's
validation data would contain another seed's test data, and the chosen settings would have
been tuned on it. The test set is therefore fixed for all seeds. Iris also contains one
duplicated flower, and a test checks that both copies stay out of the test set.

**Choosing settings without rewarding luck.** The first selection rule took the single best
epoch. On Iris it picked epoch 127, where the validation loss dipped to 0.077 while neighboring
epochs were around 0.11. Averaging over neighboring epochs, as well as over the seeds, removed
this effect.

**Measuring time and memory cleanly.** Libraries read their thread settings only when first
imported, so setting them later has no effect and gives no warning. The project raises an
error in that case. It also uses its own MNIST loader, because the one in Keras would load
TensorFlow into the NumPy and PyTorch runs and distort their memory readings.

**Keeping the documentation true.** The result tables in the README and in
[comparison.md](documentation/comparison.md) are generated from the recorded runs. Tests
compare them with the records, and also check the main statements in the text, such as "2.3
times as long".

## 9. Technical concepts demonstrated

| Area | Concepts | Where to look |
|---|---|---|
| **Mathematics** | Chain rule, matrix calculus, cross-entropy, He and Glorot initialization | [mathematics.md](documentation/mathematics.md) |
| **Neural networks from scratch** | Layers, activations, losses, backpropagation, mini-batch gradient descent | [src/neural_network](src/neural_network) |
| **Numerical computing** | Losses computed from logits, overflow-safe softmax and sigmoid, numerical gradient checks, effects of 32-bit rounding | [losses.py](src/neural_network/losses.py), [backpropagation.py](src/neural_network/backpropagation.py) |
| **TensorFlow and Keras** | `tf.GradientTape`, `tf.function` graphs, Sequential and Functional APIs, custom `PyDataset` | [src/tensorflow_keras](src/tensorflow_keras) |
| **PyTorch** | Custom `nn.Module`, autograd, explicit loops, CPU and GPU execution, safe model loading | [src/pytorch](src/pytorch) |
| **Machine learning practice** | Stratified splits, leakage prevention, choice of settings on validation data, repeated seeds, precision, recall and F1 | [src/preprocessing](src/preprocessing), [select_settings.py](experiments/select_settings.py) |
| **Performance measurement** | Process isolation, thread control, warm-up, median timing, peak memory, separating start-up from epoch time | [benchmark.py](experiments/benchmark.py), [profiling.py](src/evaluation/profiling.py) |
| **Software engineering** | Shared interface, validated configuration, pinned dependencies, automated tests, continuous integration, documented design decisions | [tests](tests), [architecture.md](documentation/architecture.md) |

Five [notebooks](notebooks/README.md) present the same material as a guided tour, from a single
neuron to PyTorch.

## 10. What sets this project apart

Compared with a project that trains one model in one framework and reports one accuracy figure:

- **It verifies the implementation, not only the accuracy.** The hand-written gradients are
  checked against numerical estimates and against the automatic differentiation of TensorFlow
  and PyTorch.
- **It is a controlled experiment.** Data, starting weights, batch order and settings are held
  identical, and a test confirms that every framework receives the same batches.
- **It has a control.** The repeated NumPy training with slightly changed weights shows how
  much of a difference rounding alone can explain.
- **It reports results that may surprise.** In this setup, the from-scratch NumPy network trains
  as fast as PyTorch on MNIST, and the GPU slows training down.
- **It states what is not known.** The documentation separates measurements from explanations,
  and names what was not examined.
- **Its numbers are checked by tests.** The result tables in the README and in
  [comparison.md](documentation/comparison.md) are tested against the files in `results/`.

## Explore further

| Reader | Suggested start |
|---|---|
| Recruiter | The [README](README.md) and the figures on this page |
| Machine learning interviewer | [mathematics.md](documentation/mathematics.md), then [backpropagation.py](src/neural_network/backpropagation.py) |
| Software engineering interviewer | [architecture.md](documentation/architecture.md), then [tests](tests) |
| Performance engineer | [comparison.md](documentation/comparison.md), then [benchmark.py](experiments/benchmark.py) |

Installation and commands are in the [README](README.md#run-it). The source code is under the
[MIT License](LICENSE). The datasets and the MNIST digits shown above keep
[their own licenses](documentation/datasets.md#credits-and-licenses).
