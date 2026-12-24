# Comparison of the four implementations

![Dashboard](../results/comparison/dashboard.png)

**In short**

- **Accuracy: no difference.** On Iris and Breast Cancer, the four confusion matrices are
  identical in every run. On MNIST, the mean accuracies differ by 0.04 percentage points
  at most, which is less than the spread between seeds.
- **Speed: it depends on the size of the task.** On the two small datasets, NumPy is
  fastest, because the frameworks spend most of their time on fixed costs. On MNIST,
  NumPy and PyTorch train equally fast, TensorFlow and Keras take more than twice as
  long, and PyTorch predicts fastest.
- **Memory: NumPy needs least**, mainly because loading a framework takes about
  300 MB (TensorFlow, Keras) or 420 MB (PyTorch) more than loading NumPy.
- **GPU: slower for training these networks**, and faster only for predicting 10,000
  images at once.

These results describe this code, on this computer, for small networks and small batches.
They do not rank the frameworks in general.

The tables and figures on this page are generated from the recorded runs. None of the
numbers in them was typed in. A test checks the statements in the text against the same
records.

```powershell
python main.py evaluate           # test scores of all trained networks
python main.py benchmark cpu      # time and memory of all implementations
python main.py benchmark data     # time to load the datasets
python main.py benchmark gpu      # PyTorch on an NVIDIA GPU, stored separately
python main.py compare            # rebuilds the tables and figures from the records
```

The saved networks are not part of the repository. In a fresh copy, create them first
with `python main.py train` for every dataset and implementation.

## Machine

<!-- generated: machine -->

|  |  |
| --- | --- |
| Processor | 12th Gen Intel(R) Core(TM) i5-12500H, 12 cores, 16 threads |
| Memory | 15.7 GB |
| System | Windows 11, Python 3.13.7 |
| Libraries | numpy 2.5.5, tensorflow 2.22.1, keras 3.16.0, torch 2.16.0+cu132 |
| Threads per run | 4 |
| Power | Mains |
| Processor load before the start | 13% |

<!-- end -->

## Method

**What is compared.** Four implementations, three datasets and every configured seed: 5
for Iris and Breast Cancer, 3 for MNIST. That makes 52 runs. Values are the mean ±
standard deviation over the seeds.

<!-- generated: networks -->

| Dataset | Parameters | Hidden units | Epochs | Batch size | Seeds |
| --- | --- | --- | --- | --- | --- |
| Iris | 131 | 16 | 150 | 32 | 5 |
| Breast Cancer | 513 | 16 | 28 | 64 | 5 |
| MNIST | 109,386 | 128, 64 | 23 | 128 | 3 |

<!-- end -->

**Test scores**
- The networks are the ones trained in earlier phases. Settings were chosen on
  validation data, and nothing was changed after the test set was used.
- Before scoring, each saved network must reproduce its recorded validation loss.
- Precision, recall and F1 are macro averages: the mean over the classes, each class
  counting the same.
- The test set is the same for every seed, so the spread shows how much the result
  depends on the starting weights, the batch order and the split between training and
  validation data. It does not show how much it depends on which samples were chosen
  for testing.

**Time**
- Every run has its own process and 4 processor threads, without a GPU. Runs never
  overlap, and the four implementations take turns going first.
- The first process of each implementation only warms up and is not counted. Loading a
  framework for the first time is slower.
- Each process trains once as a warm-up. It must match the recorded run in every epoch.
  Then it times complete trainings with new networks for at least 3 seconds and takes
  the median. MNIST trainings, and Keras on Iris, take longer than that, so they are timed
  once per seed.
- *Complete training* covers everything `fit()` does, including validation after every
  epoch. Loading the framework, loading the data and creating the network are not
  included.
- *One epoch* is the difference between a complete training and a training of one
  epoch, divided by the number of remaining epochs. *Start-up* is what is left, mainly
  building the graph.
- Prediction is timed for the whole test set, from a NumPy array to NumPy
  probabilities: 5 warm-up passes, then the median of passes for at least 1 second.

**Memory** is the physical memory of the process. A second thread reads it every 2 ms
during the warm-up training, so it does not disturb the timing.

## Test scores

![Test accuracy](../results/comparison/test_accuracy.png)

<!-- generated: test scores -->

| Dataset | Implementation | Accuracy | Precision | Recall | F1 | Loss |
| --- | --- | --- | --- | --- | --- | --- |
| Iris | NumPy | 97.33 ± 1.49% | 97.58 ± 1.36% | 97.33 ± 1.49% | 97.33 ± 1.49% | 0.0645 ± 0.0302 |
|  | TensorFlow | 97.33 ± 1.49% | 97.58 ± 1.36% | 97.33 ± 1.49% | 97.33 ± 1.49% | 0.0645 ± 0.0302 |
|  | Keras | 97.33 ± 1.49% | 97.58 ± 1.36% | 97.33 ± 1.49% | 97.33 ± 1.49% | 0.0645 ± 0.0302 |
|  | PyTorch | 97.33 ± 1.49% | 97.58 ± 1.36% | 97.33 ± 1.49% | 97.33 ± 1.49% | 0.0645 ± 0.0302 |
| Breast Cancer | NumPy | 98.07 ± 0.39% | 98.19 ± 0.51% | 97.68 ± 0.49% | 97.92 ± 0.42% | 0.0642 ± 0.0073 |
|  | TensorFlow | 98.07 ± 0.39% | 98.19 ± 0.51% | 97.68 ± 0.49% | 97.92 ± 0.42% | 0.0642 ± 0.0073 |
|  | Keras | 98.07 ± 0.39% | 98.19 ± 0.51% | 97.68 ± 0.49% | 97.92 ± 0.42% | 0.0642 ± 0.0073 |
|  | PyTorch | 98.07 ± 0.39% | 98.19 ± 0.51% | 97.68 ± 0.49% | 97.92 ± 0.42% | 0.0642 ± 0.0073 |
| MNIST | NumPy | 97.70 ± 0.12% | 97.68 ± 0.12% | 97.69 ± 0.13% | 97.68 ± 0.13% | 0.0765 ± 0.0030 |
|  | TensorFlow | 97.72 ± 0.15% | 97.71 ± 0.15% | 97.71 ± 0.16% | 97.71 ± 0.16% | 0.0762 ± 0.0028 |
|  | Keras | 97.68 ± 0.13% | 97.66 ± 0.13% | 97.67 ± 0.14% | 97.66 ± 0.14% | 0.0761 ± 0.0030 |
|  | PyTorch | 97.71 ± 0.10% | 97.70 ± 0.11% | 97.70 ± 0.11% | 97.69 ± 0.11% | 0.0763 ± 0.0029 |

<!-- end -->

Equal scores are what the experiment was built for: all four start with the same weights
and see the same batches in the same order. On MNIST, tiny rounding differences grow over
thousands of updates, so the trained networks are no longer identical. The same happens
to the NumPy network alone when its starting weights are changed by a rounding error
([details](framework_differences.md#do-they-agree)). None of the differences in this table
is evidence that one implementation learns better.

### Training, validation and test

<!-- generated: accuracy by split -->

| Dataset | Implementation | Training | Validation | Test |
| --- | --- | --- | --- | --- |
| Iris | NumPy | 98.22 ± 1.27% | 94.00 ± 4.35% | 97.33 ± 1.49% |
|  | TensorFlow | 98.22 ± 1.27% | 94.00 ± 4.35% | 97.33 ± 1.49% |
|  | Keras | 98.22 ± 1.27% | 94.00 ± 4.35% | 97.33 ± 1.49% |
|  | PyTorch | 98.22 ± 1.27% | 94.00 ± 4.35% | 97.33 ± 1.49% |
| Breast Cancer | NumPy | 99.00 ± 0.33% | 97.72 ± 1.33% | 98.07 ± 0.39% |
|  | TensorFlow | 99.00 ± 0.33% | 97.72 ± 1.33% | 98.07 ± 0.39% |
|  | Keras | 99.00 ± 0.33% | 97.72 ± 1.33% | 98.07 ± 0.39% |
|  | PyTorch | 99.00 ± 0.33% | 97.72 ± 1.33% | 98.07 ± 0.39% |
| MNIST | NumPy | 99.73 ± 0.03% | 97.75 ± 0.08% | 97.70 ± 0.12% |
|  | TensorFlow | 99.72 ± 0.03% | 97.75 ± 0.02% | 97.72 ± 0.15% |
|  | Keras | 99.73 ± 0.03% | 97.75 ± 0.06% | 97.68 ± 0.13% |
|  | PyTorch | 99.73 ± 0.03% | 97.76 ± 0.06% | 97.71 ± 0.10% |

<!-- end -->

- Training accuracy is higher than test accuracy, most clearly on MNIST (by 2 points). The
  networks fit their training data slightly too well.
- Iris scores higher on the test set than on the validation set. With 30 flowers in each,
  one flower is worth 3.3 points, so this says nothing about the network.
- Training accuracy is counted during the epoch, while the weights are still changing.

### Which mistakes are made

![Iris confusion matrices](../results/comparison/confusion_iris.png)

![Breast Cancer confusion matrices](../results/comparison/confusion_breast_cancer.png)

![MNIST confusion matrices](../results/comparison/confusion_mnist.png)

For Breast Cancer, the two kinds of mistake are not equally serious: a missed malignant
tumor is worse than a false alarm. These are the scores for the malignant class:

<!-- generated: malignant -->

| Dataset | Implementation | Recall | Precision |
| --- | --- | --- | --- |
| Breast Cancer | NumPy | 96.19 ± 1.30% | 98.56 ± 1.31% |
|  | TensorFlow | 96.19 ± 1.30% | 98.56 ± 1.31% |
|  | Keras | 96.19 ± 1.30% | 98.56 ± 1.31% |
|  | PyTorch | 96.19 ± 1.30% | 98.56 ± 1.31% |

<!-- end -->

- **Iris:** the only mistake is one virginica taken for a versicolor. It happens with four
  of the five seeds.
- **Breast Cancer:** each network misses one or two of the 42 malignant tumors, and raises
  at most one false alarm for the 72 benign ones. The threshold of 0.5 was not tuned; a
  lower one would trade fewer missed tumors for more false alarms.
- **MNIST:** the most common mistake in all four implementations is a 4 taken for a 9.

## Training time

![Training time](../results/comparison/training_time.png)

<!-- generated: training time -->

| Dataset | Implementation | Start-up | One epoch | Complete training |
| --- | --- | --- | --- | --- |
| Iris | NumPy | 0.000 ± 0.000 s | 0.247 ± 0.030 ms | 0.037 ± 0.004 s |
|  | TensorFlow | 0.125 ± 0.024 s | 3.475 ± 0.548 ms | 0.646 ± 0.104 s |
|  | Keras | 0.483 ± 0.075 s | 49.111 ± 5.973 ms | 7.850 ± 0.966 s |
|  | PyTorch | 0.000 ± 0.000 s | 2.035 ± 0.640 ms | 0.305 ± 0.096 s |
| Breast Cancer | NumPy | 0.000 ± 0.000 s | 0.481 ± 0.015 ms | 0.013 ± 0.000 s |
|  | TensorFlow | 0.112 ± 0.005 s | 5.725 ± 0.432 ms | 0.272 ± 0.010 s |
|  | Keras | 0.373 ± 0.012 s | 49.009 ± 5.621 ms | 1.745 ± 0.154 s |
|  | PyTorch | 0.000 ± 0.000 s | 3.084 ± 0.847 ms | 0.086 ± 0.024 s |
| MNIST | NumPy | 0.029 ± 0.011 s | 407.938 ± 8.007 ms | 9.411 ± 0.184 s |
|  | TensorFlow | 0.166 ± 0.111 s | 915.467 ± 53.552 ms | 21.222 ± 1.122 s |
|  | Keras | 0.401 ± 0.033 s | 937.666 ± 140.661 ms | 21.967 ± 3.203 s |
|  | PyTorch | -0.010 ± 0.030 s | 402.839 ± 25.977 ms | 9.255 ± 0.596 s |

<!-- end -->

**Small datasets.** An epoch has 3 batches on Iris and 6 on Breast Cancer, and each batch is
tiny. The calculation takes almost no time, so the fixed costs of a framework decide:

- PyTorch takes 6 to 8 times as long as NumPy, and TensorFlow 17 to 20 times.
- Keras takes about 49 ms per epoch on both datasets, although one has twice as many
  batches. Its cost is mainly per epoch, not per batch.
- TensorFlow and Keras build a graph before the first update. That is the start-up time.

**MNIST.** An epoch has 391 batches of 128 images, so the calculation itself matters more:

- NumPy and PyTorch differ by less than the spread between runs.
- TensorFlow and Keras take 2.3 times as long. The reason was not examined.
- NumPy's time includes one matrix multiplication per batch that the frameworks skip: the
  gradient for the input, which nothing uses.

"From scratch" does not mean slow loops here. NumPy hands its matrix multiplications to
OpenBLAS, a compiled library that uses the same 4 threads.

Start-up is calculated as a difference of two measurements. Where there is none, noise can
make it slightly negative, as for PyTorch on MNIST.

## Loading the framework and the data

Neither is part of the training time. Loading the framework happens once per program
start:

<!-- generated: import time -->

| Implementation | Time to load the framework |
| --- | --- |
| NumPy | 0.09 ± 0.02 s |
| TensorFlow | 4.39 ± 0.70 s |
| Keras | 4.46 ± 0.65 s |
| PyTorch | 2.26 ± 0.44 s |

<!-- end -->

All four implementations share the code that loads, splits and scales the data, so this
time is the same for all of them. It was measured in separate processes, one per seed:

<!-- generated: data loading -->

| Dataset | Samples | First time | Repeated |
| --- | --- | --- | --- |
| Iris | 150 | 293.8 ± 9.8 ms | 5.3 ± 0.3 ms |
| Breast Cancer | 569 | 302.0 ± 17.3 ms | 11.3 ± 0.1 ms |
| MNIST | 70,000 | 516.7 ± 9.6 ms | 488.7 ± 15.5 ms |

<!-- end -->

The first time also includes loading parts of scikit-learn and pandas, which takes far
longer than the two small datasets themselves. *Repeated* shows the data alone.

For a short training, loading outweighs everything else: TensorFlow takes about 4 seconds
to load, and then trains on Breast Cancer in 0.3 seconds.

## Prediction time

![Prediction time](../results/comparison/inference_time.png)

<!-- generated: inference time -->

| Dataset | Implementation | Whole test set |
| --- | --- | --- |
| Iris | NumPy | 0.025 ± 0.003 ms |
|  | TensorFlow | 0.693 ± 0.192 ms |
|  | Keras | 2.000 ± 0.252 ms |
|  | PyTorch | 0.081 ± 0.023 ms |
| Breast Cancer | NumPy | 0.022 ± 0.000 ms |
|  | TensorFlow | 0.360 ± 0.023 ms |
|  | Keras | 1.409 ± 0.033 ms |
|  | PyTorch | 0.055 ± 0.007 ms |
| MNIST | NumPy | 17.689 ± 1.143 ms |
|  | TensorFlow | 18.720 ± 0.098 ms |
|  | Keras | 21.529 ± 0.703 ms |
|  | PyTorch | 10.061 ± 0.092 ms |

<!-- end -->

- For the small test sets, the time is again mostly the fixed cost of a call.
- For 10,000 images, PyTorch is 1.8 times as fast as NumPy. NumPy and TensorFlow are
  equally fast within the spread.
- The Keras network is called directly. The method `model.predict()` was not measured.

## Memory

![Memory](../results/comparison/memory.png)

<!-- generated: memory -->

| Dataset | Implementation | Framework loaded | Before training | Peak in training | Added by training |
| --- | --- | --- | --- | --- | --- |
| Iris | NumPy | 38 ± 0 MB | 158 ± 0 MB | 158 ± 0 MB | 0 ± 0 MB |
|  | TensorFlow | 341 ± 0 MB | 385 ± 0 MB | 427 ± 0 MB | 41 ± 1 MB |
|  | Keras | 342 ± 0 MB | 386 ± 0 MB | 451 ± 1 MB | 65 ± 1 MB |
|  | PyTorch | 462 ± 0 MB | 571 ± 0 MB | 670 ± 0 MB | 98 ± 0 MB |
| Breast Cancer | NumPy | 38 ± 0 MB | 158 ± 0 MB | 158 ± 0 MB | 0 ± 0 MB |
|  | TensorFlow | 340 ± 0 MB | 386 ± 0 MB | 426 ± 1 MB | 40 ± 1 MB |
|  | Keras | 341 ± 0 MB | 386 ± 1 MB | 448 ± 1 MB | 62 ± 1 MB |
|  | PyTorch | 462 ± 0 MB | 572 ± 0 MB | 670 ± 1 MB | 98 ± 1 MB |
| MNIST | NumPy | 38 ± 0 MB | 393 ± 0 MB | 422 ± 0 MB | 30 ± 0 MB |
|  | TensorFlow | 341 ± 0 MB | 620 ± 0 MB | 866 ± 0 MB | 246 ± 0 MB |
|  | Keras | 342 ± 0 MB | 621 ± 1 MB | 764 ± 1 MB | 143 ± 1 MB |
|  | PyTorch | 462 ± 0 MB | 807 ± 1 MB | 921 ± 1 MB | 114 ± 1 MB |

<!-- end -->

- For the small datasets, most of the memory holds the libraries themselves. NumPy's 158 MB are
  mostly scikit-learn and pandas, which load the data for every implementation.
- PyTorch starts highest. This is the build with GPU support, which brings large extra
  libraries. The smaller CPU-only build was not measured.
- On MNIST, TensorFlow adds most during training. It copies the training data into its own
  memory, about 159 MB. NumPy and PyTorch use the existing arrays.

## Code

<!-- generated: code -->

| Implementation | Files | Lines of code |
| --- | --- | --- |
| NumPy | 6 | 207 |
| TensorFlow | 1 | 110 |
| Keras | 1 | 110 |
| PyTorch | 2 | 125 |

<!-- end -->

Lines without blanks, comments and docstrings. A framework saves the derivatives, not the
training loop: the NumPy network has its own layers, losses, optimizer and backward pass,
and also a numerical gradient check. Keras would need fewer lines in a normal project.
Here it also contains code to use the shared batches, and builds the network in two ways.

## PyTorch: CPU against GPU

This benchmark is separate from the comparison above. It was measured in the same way, but
only for PyTorch. TensorFlow and Keras are missing because TensorFlow does not support
GPUs on native Windows.

![PyTorch on the CPU and on the GPU](../results/gpu/cpu_vs_gpu.png)

<!-- generated: gpu machine -->

|  |  |
| --- | --- |
| Used by PyTorch | NVIDIA GeForce RTX 2050 |
| GPU memory | 4096 MB |
| Driver, CUDA | 610.74, 13.2 |
| GPU load before the start | 55% |

<!-- end -->

**Training, time per epoch**

<!-- generated: gpu against cpu, epoch -->

| Dataset | PyTorch on the CPU | PyTorch on the GPU | The GPU is |
| --- | --- | --- | --- |
| Iris | 2.035 ± 0.640 ms | 6.710 ± 1.489 ms | 3.3 times slower |
| Breast Cancer | 3.084 ± 0.847 ms | 11.872 ± 0.359 ms | 3.8 times slower |
| MNIST | 402.839 ± 25.977 ms | 939.377 ± 80.490 ms | 2.3 times slower |

<!-- end -->

**Prediction, whole test set**

<!-- generated: gpu against cpu, prediction -->

| Dataset | PyTorch on the CPU | PyTorch on the GPU | The GPU is |
| --- | --- | --- | --- |
| Iris | 0.081 ± 0.023 ms | 0.218 ± 0.024 ms | 2.7 times slower |
| Breast Cancer | 0.055 ± 0.007 ms | 0.221 ± 0.001 ms | 4.0 times slower |
| MNIST | 10.061 ± 0.092 ms | 7.288 ± 0.623 ms | 1.4 times faster |

<!-- end -->

**Training is slower on the GPU for all three datasets.** Every batch is a small piece of
work, but has fixed costs on a GPU: starting the calculation, sending the row numbers of
the batch, and waiting for the loss and the number of correct answers. MNIST pays them 391
times per epoch. This explanation follows from what the training loop does. The costs were
not measured one by one.

**Predicting 10,000 images at once is 1.4 times faster**, including copying the images to
the GPU and the result back. Here one large calculation is paid for only once. The small
test sets gain nothing.

Larger batches or larger networks should suit the GPU better. That would be a different
experiment, because both change the training itself. The GPU was also in use by the desktop
and other programs (see *load before the start*), so an idle one may be faster.

The GPU training matches the recorded CPU training: within 0.0001% on the small datasets,
and within 5% for the loss of any MNIST epoch. The CPU implementations drift apart by similar
amounts ([details](framework_differences.md#do-they-agree)).

**All GPU measurements**

<!-- generated: gpu -->

| Dataset | Start-up | One epoch | Complete training | Whole test set | Peak GPU memory |
| --- | --- | --- | --- | --- | --- |
| Iris | 0.000 ± 0.001 s | 6.710 ± 1.489 ms | 1.006 ± 0.223 s | 0.218 ± 0.024 ms | 9 ± 0 MB |
| Breast Cancer | 0.000 ± 0.000 s | 11.872 ± 0.359 ms | 0.333 ± 0.010 s | 0.221 ± 0.001 ms | 9 ± 0 MB |
| MNIST | 0.057 ± 0.089 s | 939.377 ± 80.490 ms | 21.662 ± 1.932 s | 7.288 ± 0.623 ms | 204 ± 0 MB |

<!-- end -->

## Limits of this comparison

- **One laptop, one evening.** A laptop processor changes its speed with temperature and
  power. A trial before the benchmark, whose records were replaced, was clearly slower.
  Compare the implementations with each other rather than relying on absolute times, and
  ignore small differences.
- **Other programs were running.** The load before the start is listed above for the
  processor and the GPU.
- **Few repetitions.** Three or five seeds give only a rough standard deviation. For times,
  it contains the noise of the machine as well as the effect of the seed.
- **One configuration.** Four threads, small networks, small batches, plain gradient
  descent. Any other choice could change the order.
- **Simple code on purpose.** All implementations follow the same plain training loop.
  Faster options, such as XLA, `tf.data` or `torch.compile`, were not used, so the times
  do not show what each framework can reach.
- **Memory is that of the whole process**, read every 2 ms. It depends on the installed
  build, and shorter peaks can be missed.
- **Small test sets.** One flower is 3.3 points on Iris, and one tumor is 0.9 points on
  Breast Cancer.
- **No GPU results for TensorFlow and Keras**, because of native Windows.
