# One neural network, implemented four times

[![Tests](https://github.com/mokshkhokawat10-art/NEURAL-NETWORK/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/mokshkhokawat10-art/NEURAL-NETWORK/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-3DA639)](LICENSE)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![NumPy 2.5.5](https://img.shields.io/badge/NumPy-2.5.5-013243?logo=numpy&logoColor=white)
![TensorFlow 2.22.1](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?logo=tensorflow&logoColor=white)
![Keras 3.16.0](https://img.shields.io/badge/Keras-3.16.0-D00000?logo=keras&logoColor=white)
![PyTorch 2.16.0](https://img.shields.io/badge/PyTorch-2.16.0-EE4C2C?logo=pytorch&logoColor=white)

The same dense neural network, written four times: from scratch in **NumPy** with
hand-derived backpropagation, in **low-level TensorFlow**, in **Keras** and in
**PyTorch**. All four start from the same weights, see the same batches in the same order
and use the same settings. So they can be checked against each other, and compared fairly.

[Results](#results) | [Networks](#the-networks) | [Mathematics](#the-mathematics) |
[Implementations](#the-four-implementations) | [Run it](#run-it) |
[Limitations](#limitations) | [Documentation](#documentation)

## Results

- **All four reach the same accuracy.** On the two small datasets, their confusion matrices
  are identical in every run. On MNIST, the means differ by 0.04 percentage points at most.
- **NumPy is fastest on the small datasets**, where the frameworks spend most of their time
  on fixed costs. On MNIST, NumPy and PyTorch train equally fast, while TensorFlow and
  Keras take 2.3 times as long.
- **A GPU does not help here.** PyTorch trained 2 to 4 times slower on an RTX 2050 than on
  the CPU, probably because the batches are small. Only predicting 10,000 images at once was
  faster.

These results hold for this code, on one laptop, with small networks. They do not rank the
frameworks in general.

### Accuracy on the test set

Mean ± standard deviation over 5 seeds (MNIST: 3). The test set was used only after all
settings were fixed.

<!-- generated: accuracy -->

| Implementation | Iris | Breast Cancer | MNIST |
| --- | --- | --- | --- |
| NumPy | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.70 ± 0.12% |
| TensorFlow | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.72 ± 0.15% |
| Keras | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.68 ± 0.13% |
| PyTorch | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.71 ± 0.10% |

<!-- end -->

### Time and memory on the CPU

MNIST, 4 threads, a fresh process for every run:

<!-- generated: performance -->

| Implementation | Training | Predicting 10,000 images | Peak memory | Lines of code |
| --- | --- | --- | --- | --- |
| NumPy | 9.4 ± 0.2 s | 17.7 ± 1.1 ms | 422 ± 0 MB | 207 |
| TensorFlow | 21.2 ± 1.1 s | 18.7 ± 0.1 ms | 866 ± 0 MB | 110 |
| Keras | 22.0 ± 3.2 s | 21.5 ± 0.7 ms | 764 ± 1 MB | 110 |
| PyTorch | 9.3 ± 0.6 s | 10.1 ± 0.1 ms | 921 ± 1 MB | 125 |

<!-- end -->

![Accuracy, training time, prediction time and memory for all datasets](results/comparison/dashboard.png)

### PyTorch on the CPU and on the GPU

A separate benchmark, not part of the comparison above. TensorFlow has no GPU support on
native Windows, so only PyTorch could be measured.

<!-- generated: gpu -->

| Dataset | One epoch, CPU | One epoch, GPU | Predicting the test set, CPU | Predicting the test set, GPU |
| --- | --- | --- | --- | --- |
| Iris | 2.03 ± 0.64 ms | 6.71 ± 1.49 ms | 0.08 ± 0.02 ms | 0.22 ± 0.02 ms |
| Breast Cancer | 3.08 ± 0.85 ms | 11.87 ± 0.36 ms | 0.05 ± 0.01 ms | 0.22 ± 0.00 ms |
| MNIST | 402.84 ± 25.98 ms | 939.38 ± 80.49 ms | 10.06 ± 0.09 ms | 7.29 ± 0.62 ms |

<!-- end -->

![PyTorch on the CPU and on the GPU](results/gpu/cpu_vs_gpu.png)

### Training and predictions

The NumPy network learning MNIST. The curves of the other three
[look the same](documentation/framework_differences.md#do-they-agree).

![Loss and accuracy of the NumPy network on MNIST](results/mnist/numpy/learning_curves.png)

![Test images with the predictions of the NumPy network](results/mnist/numpy/predictions.png)

Digits from MNIST by Yann LeCun and Corinna Cortes,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), enlarged and captioned.

[comparison.md](documentation/comparison.md) has the full analysis: method, machine,
precision, recall, F1, loss, confusion matrices, loading times and sources of error.

## The networks

![The network for MNIST](results/architecture/mnist.png)

<img src="results/architecture/iris.png" alt="The network for Iris" width="49%"> <img src="results/architecture/breast_cancer.png" alt="The network for Breast Cancer" width="49%">

| Dataset | Task | Training / validation / test samples |
|---|---|---|
| Iris | 3 species from 4 flower measurements | 90 / 30 / 30 |
| Breast Cancer Wisconsin | Malignant or benign from 30 measurements | 341 / 114 / 114 |
| MNIST | 10 digits from 28×28 pixels | 50,000 / 10,000 / 10,000 |

[datasets.md](documentation/datasets.md) covers sources, splits and scaling. The datasets have
[their own licenses](documentation/datasets.md#credits-and-licenses).

## The mathematics

One row of $A^{(0)}$ is one sample, and a batch has $B$ of them. $P$ holds the predicted
probabilities, $Y$ the correct answers, and $\odot$ multiplies entry by entry.

**Forward propagation.** Every layer $l$ takes a weighted sum of its inputs, adds a bias
and applies ReLU. The last layer $L$ uses softmax instead, or sigmoid for two classes:

```math
Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)}, \qquad A^{(l)} = \max\big(0, Z^{(l)}\big), \qquad P = \mathrm{softmax}\big(Z^{(L)}\big)
```

**Loss.** Cross-entropy is large when the correct class gets a low probability:

```math
\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{k} Y_{ik} \log P_{ik}
```

**Backpropagation.** The chain rule gives the error $\delta^{(l)} = \partial \mathcal{L} / \partial Z^{(l)}$
of every layer, from the last to the first. At the output, softmax and cross-entropy
combine to a simple difference:

```math
\delta^{(L)} = \frac{1}{B} (P - Y), \qquad \delta^{(l-1)} = \Big( \delta^{(l)} \big(W^{(l)}\big)^{\top} \Big) \odot \mathrm{ReLU}'\big(Z^{(l-1)}\big)
```

Each error directly gives the gradients of its layer:

```math
\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \big(A^{(l-1)}\big)^{\top} \delta^{(l)}, \qquad \frac{\partial \mathcal{L}}{\partial b^{(l)}} = \sum_{i=1}^{B} \delta^{(l)}_i
```

**Gradient descent** then moves every parameter a small step against its gradient, with
learning rate $\eta$:

```math
W^{(l)} \leftarrow W^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial W^{(l)}}, \qquad b^{(l)} \leftarrow b^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial b^{(l)}}
```

[mathematics.md](documentation/mathematics.md) derives every step and works through an
example with real numbers. The tests compare all hand-written gradients with numerical
estimates.

## The four implementations

| | NumPy | TensorFlow | Keras | PyTorch |
|---|---|---|---|---|
| **Layers** | Own code | Matrix operations | `Dense` | `nn.Linear` in an own `nn.Module` |
| **Gradients** | Own backward pass | `tf.GradientTape` | Automatic, inside `fit()` | `loss.backward()` |
| **Update** | Own code | Own code | `SGD` | `torch.optim.SGD` |
| **Training loop** | Own code | Own code | `fit()` | Own code |
| **Code** | [src/neural_network](src/neural_network) | [tensorflow_model.py](src/tensorflow_keras/tensorflow_model.py) | [keras_model.py](src/tensorflow_keras/keras_model.py) | [src/pytorch](src/pytorch) |
| **Explained in** | [numpy_network.md](documentation/numpy_network.md) | [tensorflow_network.md](documentation/tensorflow_network.md) | [keras_network.md](documentation/keras_network.md) | [pytorch_network.md](documentation/pytorch_network.md) |

[framework_differences.md](documentation/framework_differences.md) shows the same training
step in all four, side by side.

**What makes the comparison fair.** One runner prepares everything that could differ and
hands the same arrays to each implementation. No implementation imports another.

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

## Run it

Requires Python 3.13. Developed and tested on Windows 11 only. In PowerShell, from the
project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

This installs the CPU build of PyTorch. For an NVIDIA GPU, see
[environment.md](documentation/environment.md).

```powershell
python -m pytest                                            # all tests, downloads MNIST once
python main.py train --dataset iris --implementation numpy  # train and draw the curves
jupyter notebook notebooks                                  # the guided tour
```

Datasets are `iris`, `breast_cancer` and `mnist`. Implementations are `numpy`,
`tensorflow`, `keras` and `pytorch`.

**Repeat the whole comparison.** This replaces the recorded results with your own. The
trained networks are not in the repository, so training comes first:

```powershell
foreach ($d in "iris", "breast_cancer", "mnist") {
    foreach ($i in "numpy", "tensorflow", "keras", "pytorch") {
        python main.py train --dataset $d --implementation $i
    }
}
python main.py evaluate         # scores on the test set
python main.py benchmark cpu    # about 20 minutes; leave the computer alone meanwhile
python main.py benchmark data   # time to load the datasets
python main.py benchmark gpu    # needs an NVIDIA GPU
python main.py compare          # rebuilds all tables and figures, also in this file
python -m experiments.figures   # network diagrams and example predictions
```

The tables update themselves, but the text does not. `tests/test_recorded_results.py`
fails for every statement that your own measurements do not support.

## Project structure

| Path | Contents |
|---|---|
| `main.py` | The commands above |
| `config/` | One settings file per dataset |
| `src/neural_network/` | The NumPy network: layers, activations, losses, backpropagation, optimizer |
| `src/tensorflow_keras/`, `src/pytorch/` | The other three networks |
| `src/preprocessing/` | Loading, splitting and scaling the data |
| `src/evaluation/`, `src/visualization/` | Metrics, timing and memory; all figures |
| `experiments/` | Training, choice of settings, agreement checks, evaluation, benchmark, comparison |
| `notebooks/` | A [guided tour](notebooks/README.md) in five parts |
| `results/` | Every recorded run, and the figures made from them |
| `tests/` | Gradients, agreement between the networks, data, measurements, documentation |
| `.github/workflows/` | Runs the tests on GitHub, without those that need a GPU |

The reasons behind this design are in [architecture.md](documentation/architecture.md).

**Dependencies.** NumPy, pandas and scikit-learn (data only, never its neural networks),
TensorFlow, Keras, PyTorch, Matplotlib and seaborn, psutil for memory, pytest and Jupyter.
[requirements.txt](requirements.txt) pins the versions, and
[environment.md](documentation/environment.md) explains what each one is for.

## Limitations

- All times come from one laptop on one evening, with other programs running. Compare the
  implementations with each other, not with other computers.
- Three or five seeds give only a rough standard deviation.
- The networks and batches are small, and all four use the same plain training loop. Faster
  options such as XLA or `torch.compile` were not used, so the times do not show what each
  framework can reach.
- Memory is that of the whole process and depends on the installed build. PyTorch was
  measured with its larger GPU build.
- The Iris test set has 30 flowers, so one mistake costs 3.3 percentage points.
- Dense networks only. Convolutional networks would suit MNIST better.
- The Breast Cancer network is a teaching example, not a medical tool.

## Documentation

| Topic | Page |
|---|---|
| Results and method | [comparison.md](documentation/comparison.md) |
| Derivations and a worked example | [mathematics.md](documentation/mathematics.md) |
| The networks | [NumPy](documentation/numpy_network.md), [TensorFlow](documentation/tensorflow_network.md), [Keras](documentation/keras_network.md), [PyTorch](documentation/pytorch_network.md) |
| How the frameworks differ | [framework_differences.md](documentation/framework_differences.md) |
| Data, licenses, splits and scaling | [datasets.md](documentation/datasets.md) |
| Installation, dependencies and settings | [environment.md](documentation/environment.md) |
| Design and rules of the comparison | [architecture.md](documentation/architecture.md) |

## License

The source code of this project is under the [MIT License](LICENSE). It does not cover the
datasets or the MNIST digits in `results/mnist/numpy/predictions.png`, which keep
[their own licenses](documentation/datasets.md#credits-and-licenses).
