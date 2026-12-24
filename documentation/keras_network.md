# The Keras network

`src/tensorflow_keras/keras_model.py` builds the same network with Keras. Keras runs on
TensorFlow here, but the code shares nothing with
[the low-level TensorFlow network](tensorflow_network.md). Test scores and
speed are in [comparison.md](comparison.md).

```powershell
python main.py train --dataset iris --implementation keras
```

## Two APIs, one network

| | Sequential | Functional |
|---|---|---|
| Idea | List the layers in order | Call each layer on the output of an earlier one |
| Suited to | A plain chain of layers | Also branches, several inputs or several outputs |
| In this project | `build_sequential`, used for the recorded results | `build_functional` |

```python
# Sequential
keras.Sequential([
    keras.Input([4]),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(3),
])

# Functional
inputs = keras.Input([4])
hidden = keras.layers.Dense(16, activation="relu")(inputs)
keras.Model(inputs, keras.layers.Dense(3)(hidden))
```

This network is a plain chain, so both describe the same calculation. A test trains
both from the same weights and gets exactly the same history and predictions. The
[Keras notebook](../notebooks/04_keras_network.ipynb) shows it too.

## How it is built

| Part | Keras |
|---|---|
| Starting weights | `set_weights()` replaces Keras's own with the shared ones |
| Loss, from logits | `CategoricalCrossentropy` or `BinaryCrossentropy` with `from_logits=True` |
| Optimizer | `keras.optimizers.SGD`, without momentum |
| Training loop, gradients, update | Inside `fit()` |
| Batches | `SharedBatches`, a `PyDataset` that returns the shared batches in order |
| Validation | `validation_data`, evaluated in one full pass per epoch |
| Saved model | `.keras` file with layers, weights, loss and optimizer |

## What had to be set for a fair comparison

`fit()` makes several choices by itself. Each one below would have changed the
calculation or the results.

| Keras default | Set to | Why |
|---|---|---|
| `fit()` shuffles the data | `shuffle=False`, with the shared batches | Every implementation must see the same batches in the same order |
| Own random starting weights | The shared ones | Same starting point |
| Binary accuracy compares with 0.5 | `threshold=0.0` | The network returns logits, where the boundary is 0. The default counts correct answers as wrong and gives no warning |
| Validation in batches of 32 | One batch | The same single pass as the other implementations |
| XLA compiler on if there is a GPU | `jit_compile=False` | The low-level TensorFlow network does not use it |

**A detail about epochs.** `PyDataset` has an `on_epoch_end()` method, which looks like
the natural place to move on to the next epoch's batches. Keras 3.16 also calls it once
*before* the first epoch, so the first epoch's order would be skipped. Training would
still work, only not on the shared order. The comparison with NumPy exposed this.
`SharedBatches` therefore keeps one list with the batches of all epochs and does not
count epochs.

## Results

Final epoch, mean ± standard deviation over the seeds:

| Dataset | Implementation | Training loss | Validation loss | Training accuracy | Validation accuracy |
|---|---|---|---|---|---|
| Iris | NumPy | 0.0402 ± 0.0124 | 0.1021 ± 0.0355 | 98.22% ± 1.27 | 94.00% ± 4.35 |
|  | Keras | 0.0402 ± 0.0124 | 0.1021 ± 0.0355 | 98.22% ± 1.27 | 94.00% ± 4.35 |
| Breast Cancer | NumPy | 0.0421 ± 0.0077 | 0.0798 ± 0.0321 | 99.00% ± 0.33 | 97.72% ± 1.33 |
|  | Keras | 0.0421 ± 0.0077 | 0.0798 ± 0.0321 | 99.00% ± 0.33 | 97.72% ± 1.33 |
| MNIST | NumPy | 0.0152 ± 0.0006 | 0.0832 ± 0.0081 | 99.73% ± 0.03 | 97.75% ± 0.08 |
|  | Keras | 0.0152 ± 0.0006 | 0.0837 ± 0.0078 | 99.73% ± 0.03 | 97.75% ± 0.06 |

These are validation results. They are slightly optimistic, because the settings were
chosen on the same data. How closely all networks agree is shown in
[framework_differences.md](framework_differences.md).

### Iris

![Iris learning curves](../results/iris/keras/learning_curves.png)

### Breast Cancer

![Breast Cancer learning curves](../results/breast_cancer/keras/learning_curves.png)

### MNIST

![MNIST learning curves](../results/mnist/keras/learning_curves.png)
