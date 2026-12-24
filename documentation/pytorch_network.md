# The PyTorch network

`src/pytorch/` builds the same network with a custom PyTorch module and a training loop
written by hand. It runs on the CPU, like the other implementations. Only the separate
[GPU benchmark](comparison.md#pytorch-cpu-against-gpu) passes `device="cuda"`. Test scores
and speed are in [comparison.md](comparison.md).

```powershell
python main.py train --dataset iris --implementation pytorch
```

## How it is built

| File | Contents |
|---|---|
| `model.py` | `DenseNetwork`, a custom `nn.Module`: the layers and the forward pass |
| `training.py` | `PyTorchNetwork`: training and validation loops, predictions, saving and loading |

| Part | PyTorch |
|---|---|
| Dense layer | `nn.Linear` |
| Starting weights | The shared ones, transposed and copied over PyTorch's own |
| Loss, from logits | `nn.CrossEntropyLoss` or `nn.BCEWithLogitsLoss` |
| Gradients | Autograd, through `loss.backward()` |
| Optimizer | `torch.optim.SGD`, without momentum |
| Saved model | `.pt` file with the parameters and settings |

## One training step

```python
optimizer.zero_grad()                  # 1. clear the old gradients
logits = model(features)               # 2. forward pass; autograd records it
loss = loss_function(logits, targets)  # 3. loss
loss.backward()                        # 4. backward pass; fills p.grad
optimizer.step()                       # 5. p = p - learning_rate * p.grad
```

**Autograd** records the operations on tensors that need a gradient, as
`tf.GradientTape` does, but without a separate block of code. A new record is made in
every forward pass and released by `backward()`.

**Validation** runs under `torch.no_grad()`, so nothing is recorded. `model.train()`
and `model.eval()` switch layers that behave differently in training, such as dropout.
This network has none, so they change nothing here.

## What needs attention

| Point | How it is handled |
|---|---|
| Weights are stored as (units, inputs), the other way around from the other three | Transposed when copied in and out. For a layer with as many units as inputs, forgetting this would raise no error |
| `backward()` adds to the existing gradients | `zero_grad()` at the start of every step |
| The losses expect logits. An extra softmax raises no error but gives a wrong loss | The network ends at the logits |
| `torch.load()` can run code hidden in a file | `weights_only=True` accepts only tensors and plain values |

The [PyTorch notebook](../notebooks/05_pytorch_network.ipynb) demonstrates the first three.

## Results

Final epoch, mean ± standard deviation over the seeds:

| Dataset | Implementation | Training loss | Validation loss | Training accuracy | Validation accuracy |
|---|---|---|---|---|---|
| Iris | NumPy | 0.0402 ± 0.0124 | 0.1021 ± 0.0355 | 98.22% ± 1.27 | 94.00% ± 4.35 |
|  | PyTorch | 0.0402 ± 0.0124 | 0.1021 ± 0.0355 | 98.22% ± 1.27 | 94.00% ± 4.35 |
| Breast Cancer | NumPy | 0.0421 ± 0.0077 | 0.0798 ± 0.0321 | 99.00% ± 0.33 | 97.72% ± 1.33 |
|  | PyTorch | 0.0421 ± 0.0077 | 0.0798 ± 0.0321 | 99.00% ± 0.33 | 97.72% ± 1.33 |
| MNIST | NumPy | 0.0152 ± 0.0006 | 0.0832 ± 0.0081 | 99.73% ± 0.03 | 97.75% ± 0.08 |
|  | PyTorch | 0.0152 ± 0.0006 | 0.0833 ± 0.0080 | 99.73% ± 0.03 | 97.76% ± 0.06 |

These are validation results. They are slightly optimistic, because the settings were
chosen on the same data. How closely all networks agree is shown in
[framework_differences.md](framework_differences.md).

### Iris

![Iris learning curves](../results/iris/pytorch/learning_curves.png)

### Breast Cancer

![Breast Cancer learning curves](../results/breast_cancer/pytorch/learning_curves.png)

### MNIST

![MNIST learning curves](../results/mnist/pytorch/learning_curves.png)
