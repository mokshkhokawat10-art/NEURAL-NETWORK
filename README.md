# One neural network, implemented four times

The same dense neural network, written four times: from scratch in **NumPy** with
hand-derived backpropagation, in **low-level TensorFlow**, in **Keras** and in
**PyTorch**. All four start from the same weights, see the same batches in the same order
and use the same settings. That makes it possible to check them against each other and
to compare them fairly.

![Dashboard](results/comparison/dashboard.png)

## Findings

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

**Accuracy on the test set** (mean ± standard deviation over the seeds)

<!-- generated: accuracy -->

| Implementation | Iris | Breast Cancer | MNIST |
| --- | --- | --- | --- |
| NumPy | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.70 ± 0.12% |
| TensorFlow | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.72 ± 0.15% |
| Keras | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.68 ± 0.13% |
| PyTorch | 97.33 ± 1.49% | 98.07 ± 0.39% | 97.71 ± 0.10% |

<!-- end -->

**Time, memory and code**, for MNIST on the CPU with 4 threads

<!-- generated: performance -->

| Implementation | Training | Predicting 10,000 images | Peak memory | Lines of code |
| --- | --- | --- | --- | --- |
| NumPy | 9.4 ± 0.2 s | 17.7 ± 1.1 ms | 422 ± 0 MB | 207 |
| TensorFlow | 21.2 ± 1.1 s | 18.7 ± 0.1 ms | 866 ± 0 MB | 110 |
| Keras | 22.0 ± 3.2 s | 21.5 ± 0.7 ms | 764 ± 1 MB | 110 |
| PyTorch | 9.3 ± 0.6 s | 10.1 ± 0.1 ms | 921 ± 1 MB | 125 |

<!-- end -->

The full analysis, with the method, the machine and the limits of these measurements, is
in [comparison.md](documentation/comparison.md).

## The networks

| Dataset | Layers | Output |
|---|---|---|
| Iris | 4-16-3 | Softmax |
| Breast Cancer Wisconsin | 30-16-1 | Sigmoid |
| MNIST | 784-128-64-10 | Softmax |

Hidden layers use ReLU. Training is plain mini-batch gradient descent on the
cross-entropy loss.

## Run it

Requires Python 3.13. In PowerShell, from the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m pytest                                            # all tests
python main.py train --dataset iris --implementation numpy  # train and draw the curves
```

Datasets are `iris`, `breast_cancer` and `mnist`. Implementations are `numpy`,
`tensorflow`, `keras` and `pytorch`. [environment.md](documentation/environment.md)
explains the GPU build of PyTorch.

To repeat the comparison, train every combination first, then:

```powershell
python main.py evaluate
python main.py benchmark cpu
python main.py benchmark data
python main.py benchmark gpu    # needs an NVIDIA GPU
python main.py compare          # rebuilds the tables and figures, also in this file
```

## Where to find what

| Topic | Page |
|---|---|
| Design and rules of the comparison | [architecture.md](documentation/architecture.md) |
| Installation and settings | [environment.md](documentation/environment.md) |
| Data, splits and scaling | [datasets.md](documentation/datasets.md) |
| Mathematics, with the full derivation of backpropagation | [mathematics.md](documentation/mathematics.md) |
| The four networks | [NumPy](documentation/numpy_network.md), [TensorFlow](documentation/tensorflow_network.md), [Keras](documentation/keras_network.md), [PyTorch](documentation/pytorch_network.md) |
| How the frameworks differ | [framework_differences.md](documentation/framework_differences.md) |
| Results | [comparison.md](documentation/comparison.md) |

| Directory | Contents |
|---|---|
| `src/` | The four networks, data preparation, metrics and figures |
| `experiments/` | Training, evaluation, benchmark and comparison |
| `config/` | One settings file per dataset |
| `notebooks/` | A guided tour: foundations, then one notebook per implementation |
| `results/` | Every recorded run, and the figures made from them |
| `tests/` | Automated tests |
