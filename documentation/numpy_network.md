# The NumPy network: implementation and results

The mathematics is derived in [mathematics.md](mathematics.md). This page covers how
the code is organized, how its settings were chosen and how it performs on training
and validation data. **The test set has not been used.** It is reserved for the final
evaluation of all four implementations in Phase 6.

## How it is built

| File in `src/neural_network/` | Contents |
|---|---|
| `perceptron.py` | A single neuron with the perceptron learning rule |
| `activations.py` | ReLU, sigmoid, softmax |
| `layers.py` | The dense layer; He and Glorot initialization |
| `losses.py` | Mean squared error, binary and categorical cross-entropy, and the combined forms used in training |
| `optimizers.py` | Gradient descent |
| `backpropagation.py` | Forward pass, reverse pass, numerical gradient check |
| `model.py` | The complete network: train, evaluate, predict, save, load |

Every layer, activation and loss has a `forward()` and a `backward()`, so they can be
combined freely. The foundations notebook builds a different network for XOR from the
same parts. The module needs only NumPy, and a test confirms that it loads no other
machine learning library.

```powershell
python main.py train --dataset iris --implementation numpy
```

This trains once per seed, each in a fresh process, and writes to
`results/iris/numpy/`:

| File | Contents |
|---|---|
| `seed_0/history.csv` | Loss and accuracy of every epoch |
| `seed_0/run.json` | Settings used, network size and final values |
| `seed_0/model.npz` | The trained weights (not committed) |
| `learning_curves.png` | Curves over all seeds |

## How the settings were chosen

Learning rate, batch size and number of epochs were chosen with
`python -m experiments.select_settings <dataset>`:

1. Train every combination with every seed.
2. Average the validation loss over the seeds and over neighboring epochs (21 for
   Iris and Breast Cancer, 3 for MNIST).
3. Take the combination and epoch with the lowest average.

| Dataset | Learning rates | Batch sizes | Longest training |
|---|---|---|---|
| Iris | 0.01, 0.03, 0.1, 0.3, 1.0 | 8, 16, 32 | 200 epochs |
| Breast Cancer | 0.01, 0.03, 0.1, 0.3, 1.0 | 16, 32, 64 | 200 epochs |
| MNIST | 0.05, 0.1, 0.2, 0.4 | 64, 128 | 25 epochs |

The three best combinations per dataset, with mean and standard deviation over the
seeds. The full tables are in `results/<dataset>/settings_selection.csv`.

| Dataset | Rank | Learning rate | Batch size | Epochs | Validation loss | Validation accuracy |
|---|---|---|---|---|---|---|
| Iris | 1 | 0.3 | 32 | 150 | 0.0985 ± 0.0363 | 94.5% |
|  | 2 | 0.1 | 16 | 153 | 0.0992 ± 0.0355 | 94.3% |
|  | 3 | 0.1 | 8 | 102 | 0.1002 ± 0.0370 | 94.2% |
| Breast Cancer | 1 | 0.3 | 64 | 28 | 0.0793 ± 0.0301 | 97.7% |
|  | 2 | 0.03 | 32 | 148 | 0.0797 ± 0.0308 | 97.5% |
|  | 3 | 0.01 | 16 | 200 | 0.0799 ± 0.0303 | 97.4% |
| MNIST | 1 | 0.1 | 128 | 23 | 0.0832 ± 0.0085 | 97.8% |
|  | 2 | 0.2 | 128 | 19 | 0.0843 ± 0.0116 | 97.9% |
|  | 3 | 0.1 | 64 | 15 | 0.0844 ± 0.0111 | 97.8% |

**How to read this.** The differences between the best combinations are much smaller
than the differences between seeds. The chosen settings are good, but not proven to be
the best.

**Two corrections made along the way.** Both used validation data only.

- The first version of the rule took the single best epoch. On Iris it chose epoch
  127, where the loss happened to dip to 0.077 while neighboring epochs were around
  0.11. Averaging over neighboring epochs removed this effect.
- When the best value was the largest one tested, the range was extended: learning
  rate 1.0 for Iris and Breast Cancer, and 25 epochs for MNIST. The chosen batch sizes
  are also the largest tested. They were not extended, because the differences between
  batch sizes are far below the variation between seeds.

## Results

Final epoch, mean ± standard deviation over the seeds:

| Dataset | Seeds | Training loss | Validation loss | Training accuracy | Validation accuracy |
|---|---|---|---|---|---|
| Iris | 5 | 0.040 ± 0.012 | 0.102 ± 0.036 | 98.2% ± 1.3 | 94.0% ± 4.3 |
| Breast Cancer | 5 | 0.042 ± 0.008 | 0.080 ± 0.032 | 99.0% ± 0.3 | 97.7% ± 1.3 |
| MNIST | 3 | 0.015 ± 0.001 | 0.083 ± 0.008 | 99.7% ± 0.0 | 97.8% ± 0.1 |

Because the settings were chosen on this validation data, these validation results are
slightly optimistic. The test set will give the unbiased figure.

### Iris

![Iris learning curves](../results/iris/numpy/learning_curves.png)

### Breast Cancer

![Breast Cancer learning curves](../results/breast_cancer/numpy/learning_curves.png)

### MNIST

![MNIST learning curves](../results/mnist/numpy/learning_curves.png)

### What the curves show

- **The network learns all three problems**, far above the level of always guessing the
  most common class (see [datasets.md](datasets.md)).
- **Training starts above validation.** In the first epochs, training loss is higher.
  It is averaged while the weights are still improving, and validation is measured
  after the epoch.
- **Mild overfitting.** Later, training loss keeps falling while validation loss levels
  off. The network starts to fit details that do not carry over to new samples.
- **Iris varies most between seeds.** Its validation set has 30 flowers, so one mistake
  is 3.3 points.

## How correctness was checked

- Every activation and loss is compared with hand-calculated values and with
  numerical gradients.
- Backpropagation through complete networks matches numerical gradients for every
  weight, bias and input, with a relative difference below $10^{-6}$.
- The combined loss functions equal the separate steps, in value and gradient.
- Six deliberate errors, such as a missing ReLU derivative or a loss that is not
  averaged, were introduced in a temporary copy. The tests caught all six.
