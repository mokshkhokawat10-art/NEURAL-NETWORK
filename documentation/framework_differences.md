# How the four implementations differ

All four networks do the same calculation with the same data, starting weights, batch
order and settings. What differs is how much of it you write yourself. Test scores, speed
and memory are compared in [comparison.md](comparison.md).

Details: [NumPy](numpy_network.md), [TensorFlow](tensorflow_network.md),
[Keras](keras_network.md), [PyTorch](pytorch_network.md)

## The same training step, four times

**NumPy:** every step is our own code, including the backward pass.

```python
logits = forward_pass(layers, features)
loss_value = loss.forward(logits, targets)
backward_pass(layers, loss.backward())
optimizer.step(layers)
```

**Low-level TensorFlow:** a tape derives the gradients. The update is our own code.

```python
with tf.GradientTape() as tape:
    logits = compute_logits(features)
    loss = compute_loss(logits, targets)
for parameter, gradient in zip(parameters, tape.gradient(loss, parameters)):
    parameter.assign_sub(learning_rate * gradient)
```

**Keras:** one call covers all steps, batches and epochs.

```python
model.fit(batches, epochs=epochs, validation_data=validation)
```

**PyTorch:** layers, gradients and optimizer are supplied. The loop is our own code.

```python
optimizer.zero_grad()
loss = loss_function(model(features), targets)
loss.backward()
optimizer.step()
```

## Side by side

| | NumPy | TensorFlow | Keras | PyTorch |
|---|---|---|---|---|
| **Layers** | Own `Dense` class | `tf.matmul` and `+` | `keras.layers.Dense` | `nn.Linear` in an own `nn.Module` |
| **Backward pass** | Written by hand | `tf.GradientTape` | Inside `fit()` | `loss.backward()` |
| **Where gradients end up** | In each layer | Returned as a list | Not visible | In `p.grad`, added to what is there |
| **Update** | Own `GradientDescent` | `assign_sub` | `keras.optimizers.SGD` | `torch.optim.SGD` |
| **Loops over epochs and batches** | Own code | Own code | Inside `fit()` | Own code |
| **How it runs** | Step by step | As a graph, built once by `tf.function` | As a graph, built once by Keras | Step by step |
| **Loss from logits** | Own combined loss | `..._with_logits` functions | `from_logits=True`; the default expects probabilities | Always |
| **Weight shape** | (inputs, units) | (inputs, units) | (inputs, units) | (units, inputs) |
| **Default starting weights**, replaced here | None | None | Glorot uniform | Uniform, $\pm 1/\sqrt{n_{in}}$ |
| **Averaging the epoch's metrics** | 64-bit | 64-bit | 32-bit | 64-bit |
| **Saved file holds** | Arrays and settings | Variables | The complete model with optimizer | Parameters and settings |

Calculations inside the networks are 32-bit in all four. Only the averages that are
reported use the precision shown.

## Do they agree?

Each network is compared with NumPy by `experiments/check_agreement.py`. The control is
the NumPy network trained again after changing its starting weights by about $10^{-7}$,
the precision of a 32-bit number. It shows how far rounding alone moves the results.

**Gradients** for the same weights and batch, largest relative difference of any
gradient and seed:

| Dataset | TensorFlow | Keras | PyTorch | Control |
|---|---|---|---|---|
| Iris | $1.6\cdot10^{-6}$ | $1.6\cdot10^{-6}$ | $1.6\cdot10^{-6}$ | $7.9\cdot10^{-7}$ |
| Breast Cancer | $1.2\cdot10^{-5}$ | $1.2\cdot10^{-5}$ | $7.2\cdot10^{-6}$ | $3.1\cdot10^{-5}$ |
| MNIST | $1.2\cdot10^{-6}$ | $1.2\cdot10^{-6}$ | $1.8\cdot10^{-6}$ | $1.2\cdot10^{-6}$ |

**Validation loss**, largest relative difference in any epoch and seed:

| Dataset | TensorFlow | Keras | PyTorch | Control |
|---|---|---|---|---|
| Iris | $2.1\cdot10^{-4}$ | $2.1\cdot10^{-4}$ | $9.6\cdot10^{-7}$ | $1.0\cdot10^{-6}$ |
| Breast Cancer | $3.5\cdot10^{-7}$ | $3.0\cdot10^{-7}$ | $4.4\cdot10^{-7}$ | $2.8\cdot10^{-7}$ |
| MNIST | $5.2\cdot10^{-2}$ | $3.7\cdot10^{-2}$ | $2.2\cdot10^{-2}$ | $4.4\cdot10^{-2}$ |

**Accuracy** (training or validation), largest difference in any epoch and seed, in
percentage points:

| Dataset | TensorFlow | Keras | PyTorch | Control |
|---|---|---|---|---|
| Iris | None | None | None | None |
| Breast Cancer | None | None | None | None |
| MNIST | 0.16 | 0.13 | 0.14 | 0.12 |

- **Gradients** match up to rounding everywhere. Two separate automatic differentiation
  systems, TensorFlow's (also used by Keras) and PyTorch's, confirm the hand-written
  backward pass.
- **Iris and Breast Cancer** agree in accuracy at every epoch. The larger loss
  difference on Iris for TensorFlow and Keras comes from seed 4 alone. One ReLU input
  there is almost exactly 0, and rounding decides on which side it falls. The
  [TensorFlow page](tensorflow_network.md#complete-training) follows it in detail.
- **MNIST** drifts by a few percent in loss, and so does the control. With 8,993
  updates, rounding differences have time to grow. The final averages are still the same:
  validation accuracy is between 97.75% and 97.76% for all four.

So the choice of framework does not change what is learned. It changes how much code
is written and how much control there is.

## Independence

No implementation imports another. The runner in `experiments/` prepares the shared data
and passes it on. Tests confirm this, and also train each implementation while the
other frameworks are reported as not installed. The one exception is Keras, which needs
TensorFlow as its engine.
