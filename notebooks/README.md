# Notebooks

A guided tour in five parts. Read them in order: each one builds on the ones before. They
are stored with their output, so they can also be read on GitHub without running anything.

| Notebook | What it shows | Read with |
|---|---|---|
| [1. Foundations](01_foundations.ipynb) | A neuron, the perceptron and why it fails on XOR, activations, losses, gradient descent, backpropagation by hand | [mathematics.md](../documentation/mathematics.md) |
| [2. NumPy](02_numpy_network.ipynb) | Why initialization matters, one training step in detail, a full training on Iris | [numpy_network.md](../documentation/numpy_network.md) |
| [3. TensorFlow](03_tensorflow_network.ipynb) | `GradientTape`, the backward pass that TensorFlow generates, the same training twice | [tensorflow_network.md](../documentation/tensorflow_network.md) |
| [4. Keras](04_keras_network.ipynb) | Sequential and Functional models, two settings that are easy to get wrong | [keras_network.md](../documentation/keras_network.md) |
| [5. PyTorch](05_pytorch_network.ipynb) | Autograd, a custom `nn.Module`, a mistake that raises no error | [pytorch_network.md](../documentation/pytorch_network.md) |

The notebooks train on Iris only and never use a test set. The recorded results of all
runs are in [comparison.md](../documentation/comparison.md).

## Run them

After the [installation](../README.md#run-it), from the project directory:

```powershell
jupyter notebook notebooks
```

Every notebook runs on its own, from top to bottom.
