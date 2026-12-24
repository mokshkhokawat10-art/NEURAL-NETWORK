# Mathematics of the network

This page derives everything the NumPy network in `src/neural_network/` computes.
Each section names the code that implements it.

## 1. Notation

One sample is one **row**, as in the code.

| Symbol | Meaning | Shape |
|---|---|---|
| $B$ | Number of samples in the batch | |
| $X = A^{(0)}$ | Inputs | $(B, n_0)$ |
| $W^{(l)},\ b^{(l)}$ | Weights and biases of layer $l$ | $(n_{l-1}, n_l),\ (n_l)$ |
| $Z^{(l)}$ | Weighted sums of layer $l$, before activation | $(B, n_l)$ |
| $A^{(l)}$ | Outputs of layer $l$, after activation | $(B, n_l)$ |
| $P$ | Predicted probabilities | $(B, n_L)$ |
| $Y$ | Targets | $(B, n_L)$ |
| $\delta^{(l)} = \partial L / \partial Z^{(l)}$ | Error signal of layer $l$ | $(B, n_l)$ |
| $\eta$ | Learning rate | |
| $\odot$ | Multiplication entry by entry | |

The values $Z^{(L)}$ of the last layer are called **logits**.

## 2. The artificial neuron and the perceptron

*Code: `perceptron.py`*

A neuron multiplies each input by a weight, adds a bias and applies an activation
function $f$:

```math
z = \sum_j x_j w_j + b, \qquad a = f(z)
```

The weights say how much each input matters. The bias shifts the point at which
the neuron responds.

The **perceptron** uses a step: $a = 1$ if $z > 0$, otherwise $0$. It learns from its
mistakes only:

```math
w \leftarrow w + \eta\,(y - a)\,x, \qquad b \leftarrow b + \eta\,(y - a)
```

Its boundary $x \cdot w + b = 0$ is a straight line (a flat plane with more inputs).
It can learn AND and OR, but not XOR, because no straight line separates $(0,1)$ and
$(1,0)$ from $(0,0)$ and $(1,1)$. Solving XOR takes a hidden layer, and training a
hidden layer takes an activation with a useful derivative.

## 3. The dense layer

*Code: `Dense` in `layers.py`*

A layer is many neurons sharing the same inputs. Matrix multiplication computes all
of them for all samples at once:

```math
Z^{(l)} = A^{(l-1)} W^{(l)} + b^{(l)}, \qquad Z^{(l)}_{ik} = \sum_j A^{(l-1)}_{ij} W^{(l)}_{jk} + b^{(l)}_k
```

**Forward propagation** repeats this layer by layer, with
$A^{(l)} = \mathrm{ReLU}(Z^{(l)})$ for hidden layers. Without an activation, stacked
layers would collapse into one: $(XW_1)W_2 = X(W_1W_2)$.

## 4. Activation functions

*Code: `activations.py`*

**ReLU** passes positive values and blocks the rest:

```math
\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases}1 & z > 0\\ 0 & z \le 0\end{cases}
```

The derivative does not exist at exactly 0. This project uses 0 there, as
TensorFlow and PyTorch do.

**Sigmoid** turns a number into a probability:

```math
\sigma(z) = \frac{1}{1+e^{-z}}, \qquad \sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \sigma(z)\,\big(1-\sigma(z)\big)
```

The second form holds because $1-\sigma(z) = e^{-z}/(1+e^{-z})$.

**Softmax** turns a row of numbers into probabilities that sum to 1:

```math
p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}
```

Every output depends on every input of the row. With $S=\sum_j e^{z_j}$, the
quotient rule gives, for $k=m$ and $k \ne m$:

```math
\frac{\partial p_k}{\partial z_k} = \frac{e^{z_k}S - e^{z_k}e^{z_k}}{S^2} = p_k(1-p_k), \qquad \frac{\partial p_k}{\partial z_m} = \frac{0 - e^{z_k}e^{z_m}}{S^2} = -p_k p_m
```

**Overflow.** $e^{1000}$ is too large for a computer to store. Softmax does not
change when the same number is subtracted from every $z$ in a row, so the code
subtracts the maximum first. For $z<0$, sigmoid uses the equal form
$e^{z}/(1+e^{z})$.

## 5. Weight initialization

*Code: `he_normal`, `glorot_normal`, `initialize_parameters` in `layers.py`*

**Weights must differ.** If two units of a layer start with equal weights, they
produce equal outputs, receive equal gradients and stay equal forever. Random values
break this symmetry. Biases can start at zero.

**The spread matters.** Take independent weights and inputs, with the weights having
mean 0. For one weighted sum over $n_{in}$ inputs:

```math
\mathrm{Var}(z) = n_{in}\,\mathrm{Var}(w)\,\mathbb{E}[a^2]
```

If $n_{in}\mathrm{Var}(w)$ is above or below what keeps this constant, the signal grows
or shrinks at every layer.

- **He, for ReLU layers.** If $z$ is symmetric around 0, ReLU removes half of its
  squared size: $\mathbb{E}[a^2] = \tfrac12 \mathrm{Var}(z)$. Keeping the variance
  constant then requires $\tfrac12 n_{in}\mathrm{Var}(w) = 1$, so
  ```math
  \mathrm{Var}(w) = \frac{2}{n_{in}}
  ```
- **Glorot, for the output layer.** With no ReLU after it, the forward signal needs
  $\mathrm{Var}(w) = 1/n_{in}$, while the same argument for the backward signal needs
  $1/n_{out}$. Glorot averages $n_{in}$ and $n_{out}$:
  ```math
  \mathrm{Var}(w) = \frac{2}{n_{in}+n_{out}}
  ```

## 6. Loss functions

*Code: `losses.py`*

The loss measures how wrong the predictions are, in one number to be minimized.

**Mean squared error**, over all $N$ predicted values:

```math
L = \frac{1}{N}\sum (p-y)^2, \qquad \frac{\partial L}{\partial p} = \frac{2(p-y)}{N}
```

**Binary cross-entropy**, for one sigmoid output:

```math
L = -\frac1B\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big], \qquad \frac{\partial L}{\partial p_i} = \frac{1}{B}\,\frac{p_i-y_i}{p_i(1-p_i)}
```

**Categorical cross-entropy**, for softmax outputs and one-hot targets:

```math
L = -\frac1B\sum_i\sum_k y_{ik}\log p_{ik}, \qquad \frac{\partial L}{\partial p_{ik}} = -\frac{1}{B}\,\frac{y_{ik}}{p_{ik}}
```

Cross-entropy is the negative log-probability that the model gives to the correct
answers. Minimizing it makes the observed labels as likely as possible.

**Why not mean squared error for classification?** Through a sigmoid, its gradient is
proportional to $(p-y) p(1-p)$. A confident wrong answer has $p(1-p) \approx 0$, so
the network barely learns from its worst mistakes. Section 7.1 shows that
cross-entropy does not have this problem.

## 7. Backpropagation

*Code: `backward()` in each layer, joined by `backward_pass` in `backpropagation.py`*

Training needs $\partial L/\partial W^{(l)}$ and $\partial L/\partial b^{(l)}$ for every
layer. Backpropagation gets them all in one reverse pass by applying the **chain
rule** and reusing the error signal $\delta^{(l)}$ of each layer for the one before it.

### 7.1 The output layer

**Softmax with categorical cross-entropy.** Take one sample, leave out the factor
$1/B$, and apply the chain rule through every $p_k$, using the derivatives from
section 4:

```math
\frac{\partial L}{\partial z_m} = \sum_k \frac{\partial L}{\partial p_k}\frac{\partial p_k}{\partial z_m} = \underbrace{-\frac{y_m}{p_m}\,p_m(1-p_m)}_{k=m} + \sum_{k\neq m}\frac{y_k}{p_k}\,p_k p_m = -y_m + p_m\sum_k y_k
```

The targets sum to 1, so this is simply $p_m - y_m$.

**Sigmoid with binary cross-entropy** gives the same result, because the
$p(1-p)$ terms cancel:

```math
\frac{\partial L}{\partial z} = \frac{p-y}{p(1-p)}\cdot p(1-p) = p-y
```

For the whole batch, both cases become

```math
\boxed{\delta^{(L)} = \frac1B\,(P-Y)}
```

The error signal is the difference between prediction and target, however confident
the prediction was.

### 7.2 The weights and biases of a layer

$W_{jk}$ affects the loss only through $Z_{ik}$, for every sample $i$, and
$\partial Z_{ik}/\partial W_{jk} = A^{(l-1)}_{ij}$:

```math
\frac{\partial L}{\partial W^{(l)}_{jk}} = \sum_i \delta^{(l)}_{ik} A^{(l-1)}_{ij} \quad\Longrightarrow\quad \boxed{\frac{\partial L}{\partial W^{(l)}} = \big(A^{(l-1)}\big)^{\!\top}\delta^{(l)}}
```

The bias is added with factor 1, so its gradient is the sum over samples:

```math
\boxed{\frac{\partial L}{\partial b^{(l)}_k} = \sum_i \delta^{(l)}_{ik}}
```

### 7.3 Passing the error to the previous layer

$A^{(l-1)}_{ij}$ feeds every unit $k$ of layer $l$, with
$\partial Z^{(l)}_{ik}/\partial A^{(l-1)}_{ij} = W^{(l)}_{jk}$:

```math
\frac{\partial L}{\partial A^{(l-1)}} = \delta^{(l)}\big(W^{(l)}\big)^{\!\top}
```

ReLU works on each entry separately, so its derivative multiplies entry by entry:

```math
\boxed{\delta^{(l-1)} = \Big(\delta^{(l)}\big(W^{(l)}\big)^{\!\top}\Big)\odot \mathrm{ReLU}'\big(Z^{(l-1)}\big)}
```

### 7.4 The algorithm and the code

| Step | Equation | Code |
|---|---|---|
| 1. Forward | $Z^{(l)} = A^{(l-1)}W^{(l)}+b^{(l)}$, $A^{(l)}=\mathrm{ReLU}(Z^{(l)})$ | `forward_pass` |
| 2. Loss | $L$ from logits and targets | `SoftmaxCrossEntropy.forward` |
| 3. Output error | $\delta^{(L)} = (P-Y)/B$ | `SoftmaxCrossEntropy.backward` |
| 4. Layer gradients | $(A^{(l-1)})^\top\delta^{(l)}$ and $\sum_i\delta^{(l)}_i$ | `Dense.backward` |
| 5. Pass back | $\delta^{(l)}(W^{(l)})^\top$ | returned by `Dense.backward` |
| 6. Through ReLU | $\odot\ \mathrm{ReLU}'(Z^{(l-1)})$ | `ReLU.backward` |
| 7. Repeat 4 to 6 | until the first layer | `backward_pass` |
| 8. Update | $W \leftarrow W - \eta \partial L/\partial W$ | `GradientDescent.step` |

Each layer stores its input during the forward pass because step 4 needs it. The
reverse pass costs about as much as the forward pass, however many weights there are.

### 7.5 Worked example

One sample, two inputs, two hidden ReLU units, two classes. The correct class is the
second one.

```math
x=\begin{pmatrix}1&2\end{pmatrix},\quad W^{(1)}=\begin{pmatrix}0.5&-1\\0.25&0.5\end{pmatrix},\quad b^{(1)}=\begin{pmatrix}0&-0.5\end{pmatrix},\quad W^{(2)}=\begin{pmatrix}1&-1\\2&1\end{pmatrix},\quad b^{(2)}=\begin{pmatrix}0&0\end{pmatrix}
```

**Forward**

- $z^{(1)} = (1\cdot0.5+2\cdot0.25,\ \ 1\cdot(-1)+2\cdot0.5-0.5) = (1,\ -0.5)$
- $a^{(1)} = (1,\ 0)$. The second unit is switched off.
- $z^{(2)} = (1,\ -1)$, so $p = (0.8808,\ 0.1192)$
- $L = -\log 0.1192 = 2.1269$. The network is confidently wrong.

**Backward**

- $\delta^{(2)} = p-y = (0.8808,\ -0.8808)$
- $\partial L/\partial W^{(2)} = a^{(1)\top}\delta^{(2)} = \begin{pmatrix}0.8808&-0.8808\\0&0\end{pmatrix}$
- $\delta^{(2)}W^{(2)\top} = (1.7616,\ 0.8808)$
- $\delta^{(1)} = (1.7616,\ 0)$. No error reaches the unit that was switched off.
- $\partial L/\partial W^{(1)} = x^\top\delta^{(1)} = \begin{pmatrix}1.7616&0\\3.5232&0\end{pmatrix}$

**Update** with $\eta=0.01$: the loss falls from 2.1269 to 1.9147.

These numbers are checked by `test_worked_example_from_the_documentation`.

## 8. Gradient descent

*Code: `optimizers.py`, and `fit` in `model.py`*

The gradient points in the direction in which the loss rises fastest, so each update
goes the other way:

```math
W \leftarrow W-\eta\frac{\partial L}{\partial W}, \qquad b \leftarrow b-\eta\frac{\partial L}{\partial b}
```

To first order, one step changes the loss by $-\eta \lVert\nabla L\rVert^2$, which is
never an increase. That only holds for small steps:

- If the **learning rate** is too small, training is slow.
- If it is too large, steps overshoot, and the loss jumps around or grows without
  limit. On the curve $L=\tfrac c2 w^2$, each step multiplies $w$ by $(1-\eta c)$, so
  training diverges once $\eta > 2/c$.

**Batches.** The mean gradient of a random batch equals the full gradient on average,
at a fraction of the cost.

| Variant | Samples per update |
|---|---|
| Batch gradient descent | All |
| Mini-batch (used here) | A few, such as 16 |
| Stochastic | One |

**Epoch.** One pass over all training samples: $\lceil n/B\rceil$ updates.

## 9. Checking the gradients

*Code: `numerical_gradient` and `gradient_error` in `backpropagation.py`*

A wrong gradient often still trains, only worse, so backpropagation is compared with
an estimate that uses no calculus. Nudge one weight both ways and measure the loss:

```math
\frac{\partial L}{\partial w} \approx \frac{L(w+\varepsilon)-L(w-\varepsilon)}{2\varepsilon}, \qquad \varepsilon=10^{-5}
```

The error of this estimate shrinks with $\varepsilon^2$. The two gradients $g$ and
$\hat g$ are compared by relative difference:

```math
\frac{\lVert g-\hat g\rVert}{\lVert g\rVert+\lVert\hat g\rVert}
```

The tests require less than $10^{-7}$ for each activation and loss, and less than
$10^{-6}$ for every weight matrix, bias vector and the inputs of complete networks.
This check runs in 64-bit; training runs in 32-bit.
