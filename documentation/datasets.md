# Datasets and preprocessing

All four implementations train on the same prepared arrays. This page explains
how they are made and why.

```python
from src.config import load_config
from src.preprocessing.pipeline import make_batches, prepare_dataset

config = load_config("iris")
data = prepare_dataset(config, seed=0)
batches = make_batches(len(data.train.features), config.batch_size, config.epochs, seed=0)

rows = batches[0][0]                # first batch of the first epoch
features = data.train.features[rows]  # (32, 4)
targets = data.train.targets[rows]    # (32, 3)
```

## The datasets

| | Iris | Breast Cancer Wisconsin (Diagnostic) | MNIST |
|---|---|---|---|
| Samples | 150 flowers | 569 tumor samples | 70,000 images |
| Inputs | 4 measurements in cm | 30 measurements of cell nuclei | 28×28 pixels = 784 |
| Classes | 3 species, 50 each | 212 malignant, 357 benign | 10 digits |
| Missing values | None | None | None |
| Source | scikit-learn | scikit-learn | Downloaded once |

**What accuracy means here.** Always guessing the most common class would score
33.3% on the Iris test set, 63.2% on Breast Cancer (72 of 114) and 11.4% on MNIST
(1,135 of 10,000). Results are only meaningful above those levels.

**Breast Cancer classes.** scikit-learn numbers malignant as 0 and benign as 1.
This project keeps that, so the network's output is the probability that a sample
is **benign**.

## MNIST download

The first use downloads `mnist.npz` (11.5 MB) into `data/`; later runs use that
copy. The address and SHA-256 checksum are the ones in the Keras source code.

- A download gets its final name only after the checksum matches, so an
  interrupted or altered download is never used.
- The local copy is checked on every load. A mismatch stops the program and asks
  you to delete the file. It is not deleted automatically.
- The project does not use Keras's own loader, because that would load TensorFlow
  into the NumPy and PyTorch runs and distort their memory readings.

## Credits and licenses

The datasets belong to their authors and keep their own licenses. The
[MIT License](../LICENSE) of this project's source code does not cover them.

| Dataset | Credit | License |
|---|---|---|
| Iris | Fisher, R. (1936). *Iris* [Dataset]. UCI Machine Learning Repository. [doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Breast Cancer | Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. [doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MNIST | Yann LeCun and Corinna Cortes, derived from the original NIST datasets | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |

The first two licenses are those stated by UCI. The scikit-learn copy of Iris corrects two
data points that are wrong in the UCI version. The MNIST license is the one stated by
[Keras](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py), whose
file this project downloads.

**What is in this repository.** No dataset files: scikit-learn includes the first two, and
MNIST is downloaded into `data/`, which Git ignores. The only dataset content is 20 MNIST
digits in `results/mnist/numpy/predictions.png`. They are enlarged, shown dark on white and
captioned, and they stay under CC BY-SA 3.0.

**If you share the data or that figure:**

- Both licenses require credit, a link to the license and a note of any changes.
- CC BY-SA 3.0 also requires adapted versions to be shared under the same or a compatible
  license.

## Steps, in order

### 1. Split

| Dataset | Training | Validation | Test |
|---|---|---|---|
| Iris | 90 | 30 | 30 |
| Breast Cancer | 341 | 114 | 114 |
| MNIST | 50,000 | 10,000 | 10,000 (official test set) |

- **Training** data sets the weights, **validation** data guides the choice of
  settings, and **test** data is used once at the end.
- Splits are **stratified**: each keeps the class proportions of the whole. In
  Iris, every validation and test set has exactly 10 flowers per species.
- **The test set is the same for every seed.** The seed only divides the remaining
  samples into training and validation. If each seed drew its own test set, one
  seed's validation data would contain another seed's test data, and settings chosen
  on validation data would have been tuned on test data. For MNIST, the official
  test set also keeps results comparable with published ones.

### 2. Fill missing values (Iris and Breast Cancer)

A gap is replaced by the feature's median in the training data. The median is
used because outliers barely affect it. The published datasets have no gaps, so
this step currently changes nothing. It is tested on data with gaps added.

### 3. Scale

Gradient descent uses one learning rate for all weights, and the gradient for a
weight is proportional to its input:

```math
\frac{\partial L}{\partial W_{jk}} = \frac{1}{B}\sum_{i=1}^{B} x_{ij}\,\delta_{ik}
```

Here $x_{ij}$ is input $j$ of sample $i$, and $\delta_{ik}$ is the error signal at
unit $k$. In Breast Cancer, one feature never exceeds 0.03 while another reaches
4,254. Without scaling, no single learning rate suits both.

**Iris and Breast Cancer: standardization.** Each feature gets mean 0 and
standard deviation 1:

```math
z = \frac{x-\mu}{\sigma}, \qquad \mu=\frac{1}{n}\sum_{i} x_i, \qquad \sigma=\sqrt{\frac{1}{n}\sum_{i}(x_i-\mu)^2}
```

A feature with the same value everywhere becomes 0.

**MNIST: division by 255.** All pixels share the same known range, so this maps
them to 0–1 and keeps empty background at exactly 0. Standardizing each pixel
would be a poor fit: 67 pixels are identical in all 60,000 official training
images, and pixels that almost never vary would be blown up to large values.

**No leakage.** The split comes first, and the median, $\mu$ and $\sigma$ are
computed from training data only. A test replaces the validation and test data
with extreme values and confirms that the training data does not change.

### 4. Encode the targets

| Classes | Output layer | Target for one sample |
|---|---|---|
| 2 | One sigmoid unit | One number, 0 or 1 |
| 3 or more | One softmax unit per class | One-hot: 1 at the correct class, 0 elsewhere |

For Iris, class 2 becomes $[0, 0, 1]$. The plain class numbers are kept too, for
computing accuracy.

### 5. Batch

Every epoch visits each training sample once, in a new random order set by the
seed. The last batch of an epoch is smaller when the samples do not divide evenly.

| Dataset | Batch size | Batches per epoch | Last batch | Weight updates in a full run |
|---|---|---|---|---|
| Iris | 32 | 3 | 26 | 450 |
| Breast Cancer | 64 | 6 | 21 | 168 |
| MNIST | 128 | 391 | 80 | 8,993 |

The order is created here, not by each framework, because the same seed produces
a different shuffle in each library.

## What each implementation receives

| Array | Type | Shape |
|---|---|---|
| `features` | 32-bit float | (samples, inputs) |
| `targets` | 32-bit float | (samples, outputs) |
| `labels` | 64-bit integer | (samples,) |
| `indices` | 64-bit integer | (samples,), rows in the original dataset |

`tests/test_shared_data.py` checks that `features` and `targets` arrive unchanged. NumPy, TensorFlow,
Keras and PyTorch each prepare the data in a separate process and load every
batch of two epochs into their own tensors. The contents are then hashed. The
hashes match exactly for all three datasets and two seeds.

## The duplicated Iris flower

Iris contains one duplicated flower, in rows 101 and 142 (counting from 0). The
published 150 rows are kept. If one copy were in the training data and the other in
the test data, the network would be tested on a flower it had already seen.

The fixed split (`TEST_SPLIT_SEED = 1` in `pipeline.py`) keeps both copies out of the
test set, and a test checks this. For all five seeds, both copies also end up in the
same part of the remaining data. Breast Cancer and MNIST have no duplicated samples.
