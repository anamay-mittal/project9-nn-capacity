# 2. Model, losses and backpropagation

This section defines the network used in every experiment, states the training objective as a penalized negative log-likelihood, and derives its gradient. The derivation is written to match `nn/model.py::loss_and_grads` line by line: that function is the only place in the project where gradients are computed, and the training loop, the gradient check and the linear baselines all call it.

## 2.1 Architecture and notation

A minibatch is a matrix $X \in \mathbb{R}^{n\times d}$ whose $i$-th row $x_i^\top$ is one example. The network has one hidden layer of width $m$ and $k$ outputs, with parameters $W_1 \in \mathbb{R}^{m\times d}$, $b_1 \in \mathbb{R}^m$, $W_2 \in \mathbb{R}^{k\times m}$ and $b_2 \in \mathbb{R}^k$. Weight matrices are stored as (fan-out, fan-in), so each row of $W_1$ is the incoming weight vector of one hidden unit. With $\mathbf{1} \in \mathbb{R}^n$ the all-ones vector, the forward pass is

$$
A = XW_1^\top + \mathbf{1}b_1^\top \in \mathbb{R}^{n\times m}, \qquad H = \varphi(A) \in \mathbb{R}^{n\times m}, \qquad Z = HW_2^\top + \mathbf{1}b_2^\top \in \mathbb{R}^{n\times k},
$$

where $\varphi$ acts elementwise. In the code the term $\mathbf{1}b^\top$ is NumPy broadcasting of a shape-$(m,)$ or $(k,)$ vector over the rows. Two activations are implemented: tanh, used in all main experiments, and ReLU, used only in the gradient check. Their derivatives are

$$
\tanh'(a) = 1 - \tanh^2(a), \qquad \mathrm{relu}'(a) = \mathbb{1}[a > 0].
$$

ReLU is not differentiable at $a = 0$; the code takes the derivative there to be $0$ (`(A > 0)`), which is a valid element of the subdifferential $[0,1]$. The number of trainable parameters is

$$
p = m(d+1) + k(m+1),
$$

counting the $md$ entries of $W_1$, the $m$ entries of $b_1$, the $km$ entries of $W_2$ and the $k$ entries of $b_2$ (`n_params`).

## 2.2 Output distributions and losses

Both losses are mean negative log-likelihoods (NLL) of a conditional model $p(y \mid x)$ whose parameter is the network output $z = z(x)$, the corresponding row of $Z$.

**Regression.** We take $y \mid x \sim \mathcal{N}(z, \sigma^2 I_k)$ with $\sigma^2$ fixed and not learned. For one example,

$$
-\log p(y_i \mid x_i) = \frac{1}{2\sigma^2}\lVert z_i - y_i\rVert^2 + \frac{k}{2}\log(2\pi\sigma^2).
$$

The implemented loss is

$$
L_{\mathrm{reg}} = \frac{1}{2n}\sum_{i=1}^n \lVert z_i - y_i\rVert^2 = \frac{1}{2n}\lVert Z - Y\rVert_F^2 ,
$$

which is the mean NLL with the additive constant $\frac{k}{2}\log(2\pi\sigma^2)$ dropped and the remainder multiplied by $\sigma^2$ (equivalently, the mean NLL at $\sigma^2 = 1$ without its constant). Neither change moves the minimizer of the data term. With weight decay present, the factor $\sigma^2$ means that the $\lambda$ below corresponds to $\lambda/\sigma^2$ relative to the exact NLL; we report $\lambda$ on the implemented scale. Targets $Y \in \mathbb{R}^{n\times k}$; a one-dimensional target vector is reshaped to $(n, 1)$ by `_as_2d`.

**Classification.** We take $y \mid x \sim \mathrm{Categorical}(\mathrm{softmax}(z))$, with $\mathrm{softmax}(z)_j = e^{z_j} / \sum_{l=1}^k e^{z_l}$. Encoding labels as one-hot rows of $Y \in \{0,1\}^{n\times k}$ and writing $P = \mathrm{softmax}(Z)$ row-wise, the mean NLL is the cross-entropy

$$
L_{\mathrm{cls}} = -\frac{1}{n}\sum_{i=1}^n \sum_{j=1}^k y_{ij}\log p_{ij}.
$$

**Objective.** Weight decay adds $\frac{\lambda}{2}\left(\lVert W_1\rVert_F^2 + \lVert W_2\rVert_F^2\right)$; biases are not penalized. Writing $L$ for $L_{\mathrm{reg}}$ or $L_{\mathrm{cls}}$, the training objective is

$$
J(W_1, b_1, W_2, b_2) = L + \frac{\lambda}{2}\left(\lVert W_1\rVert_F^2 + \lVert W_2\rVert_F^2\right).
$$

## 2.3 Output error

Define the output error $\Delta_2 = \partial L / \partial Z \in \mathbb{R}^{n\times k}$. Because $L$ is a mean of per-example terms $L_i$ that each depend only on row $i$ of $Z$, $(\Delta_2)_{il} = \frac{1}{n}\,\partial L_i / \partial z_{il}$.

**Regression.** With $L_i = \frac12\lVert z_i - y_i\rVert^2$, $\partial L_i/\partial z_{il} = z_{il} - y_{il}$, so

$$
\Delta_2 = \frac{1}{n}(Z - Y).
$$

**Classification.** Fix one example and drop the index $i$. Let $S = \sum_l e^{z_l}$, so $p_j = e^{z_j}/S$ and $\partial S/\partial z_l = e^{z_l}$. By the quotient rule,

$$
\frac{\partial p_j}{\partial z_l} = \frac{\delta_{jl}e^{z_j}}{S} - \frac{e^{z_j}e^{z_l}}{S^2} = p_j(\delta_{jl} - p_l).
$$

With $L_i = -\sum_j y_j \log p_j$, the chain rule gives

$$
\frac{\partial L_i}{\partial z_l} = -\sum_{j=1}^k \frac{y_j}{p_j}\,p_j(\delta_{jl} - p_l) = -y_l + p_l\sum_{j=1}^k y_j = p_l - y_l,
$$

using $\sum_j y_j = 1$ for a one-hot (or any probability-vector) target. Hence $\Delta_2 = \frac1n(P - Y)$.

**Common form.** In both cases

$$
\Delta_2 = \frac{1}{n}(\hat Y - Y), \qquad \hat Y = \begin{cases} Z & \text{regression,} \\ \mathrm{softmax}(Z) & \text{classification.} \end{cases}
$$

This is not a coincidence. Both output models are exponential families in which $z$ is the natural parameter, $\log p(y \mid z) = y^\top z - \psi(z) + c(y)$, with log-partition $\psi(z) = \frac12\lVert z\rVert^2$ for the unit-variance Gaussian and $\psi(z) = \log\sum_j e^{z_j}$ for the categorical. The identity link and the softmax are the canonical links of a generalized linear model, and the NLL gradient is $\nabla\psi(z) - y = \mathbb{E}[y \mid z] - y$, prediction minus target. Everything after $\hat Y$ is task-independent, which is why one implementation serves both tasks.

## 2.4 Backward pass

All remaining gradients follow from the chain rule applied entrywise to the forward equations. Weight-decay terms contribute $\partial/\partial W\,\frac{\lambda}{2}\lVert W\rVert_F^2 = \lambda W$ and are added at the end.

**Output layer.** Entrywise, $z_{il} = \sum_{j=1}^m H_{ij}(W_2)_{lj} + (b_2)_l$, so $\partial z_{il}/\partial (W_2)_{lj} = H_{ij}$ and $\partial z_{il}/\partial (b_2)_l = 1$, while $z_{il'}$ for $l' \neq l$ does not depend on $(W_2)_{lj}$. Summing over the examples,

$$
\frac{\partial L}{\partial (W_2)_{lj}} = \sum_{i=1}^n (\Delta_2)_{il}H_{ij} = (\Delta_2^\top H)_{lj}, \qquad \frac{\partial L}{\partial (b_2)_l} = \sum_{i=1}^n (\Delta_2)_{il} = (\Delta_2^\top\mathbf{1})_l .
$$

**Hidden layer.** $H_{ij}$ affects every output of example $i$: $\partial L/\partial H_{ij} = \sum_{l=1}^k (\Delta_2)_{il}(W_2)_{lj} = (\Delta_2 W_2)_{ij}$. Since $H_{ij} = \varphi(A_{ij})$ depends only on $A_{ij}$, the hidden error $\Delta_1 = \partial L/\partial A$ is

$$
(\Delta_1)_{ij} = (\Delta_2 W_2)_{ij}\,\varphi'(A_{ij}), \qquad \text{i.e.} \qquad \Delta_1 = (\Delta_2 W_2)\odot\varphi'(A).
$$

**Input layer.** Entrywise, $A_{ij} = \sum_{r=1}^d X_{ir}(W_1)_{jr} + (b_1)_j$, so by the same argument as for $W_2$,

$$
\frac{\partial L}{\partial (W_1)_{jr}} = \sum_{i=1}^n (\Delta_1)_{ij}X_{ir} = (\Delta_1^\top X)_{jr}, \qquad \frac{\partial L}{\partial (b_1)_j} = (\Delta_1^\top\mathbf{1})_j .
$$

**Result.** Adding the weight-decay terms, the gradient of $J$ is

$$
\nabla_{W_2}J = \Delta_2^\top H + \lambda W_2, \qquad \nabla_{b_2}J = \Delta_2^\top\mathbf{1},
$$

$$
\Delta_1 = (\Delta_2 W_2)\odot\varphi'(A),
$$

$$
\nabla_{W_1}J = \Delta_1^\top X + \lambda W_1, \qquad \nabla_{b_1}J = \Delta_1^\top\mathbf{1}.
$$

Each gradient must have the shape of its parameter, and each error the shape of the pre-activation it belongs to:

| Quantity | Product | Shape |
|---|---|---|
| $\Delta_2$ | $\frac1n(\hat Y - Y)$ | $(n\times k)$ |
| $\nabla_{W_2}J$ | $\Delta_2^\top H$: $(k\times n)(n\times m)$ | $(k\times m)$, as $W_2$ |
| $\nabla_{b_2}J$ | $\Delta_2^\top\mathbf{1}$: $(k\times n)(n\times 1)$ | $(k)$, as $b_2$ |
| $\Delta_2 W_2$ | $(n\times k)(k\times m)$ | $(n\times m)$, as $H$ |
| $\Delta_1$ | $(n\times m)\odot(n\times m)$ | $(n\times m)$, as $A$ |
| $\nabla_{W_1}J$ | $\Delta_1^\top X$: $(m\times n)(n\times d)$ | $(m\times d)$, as $W_1$ |
| $\nabla_{b_1}J$ | $\Delta_1^\top\mathbf{1}$: $(m\times n)(n\times 1)$ | $(m)$, as $b_1$ |

## 2.5 Correspondence with the code

The table maps each equation to the expression that implements it in `nn/model.py`. Unless stated otherwise the expression is in `loss_and_grads`; `forward`, `_data_loss_and_yhat` and `_penalty` are the helpers it calls.

| Equation | Code expression | Location |
|---|---|---|
| $A = XW_1^\top + \mathbf{1}b_1^\top$ | `A = X @ params["W1"].T + params["b1"]` | `forward` |
| $H = \varphi(A)$ | `H = act(A, activation)` | `forward` |
| $Z = HW_2^\top + \mathbf{1}b_2^\top$ | `Z = H @ params["W2"].T + params["b2"]` | `forward` |
| $L_{\mathrm{reg}}$, $\hat Y = Z$ | `0.5 * np.sum((Z - Y) ** 2) / n, Z` | `_data_loss_and_yhat` |
| $\log P$ | `logp = log_softmax(Z)` | `_data_loss_and_yhat` |
| $L_{\mathrm{cls}}$, $\hat Y = \mathrm{softmax}(Z)$ | `-np.sum(Y * logp) / n, np.exp(logp)` | `_data_loss_and_yhat` |
| $\frac{\lambda}{2}(\lVert W_1\rVert_F^2 + \lVert W_2\rVert_F^2)$ | `0.5 * weight_decay * sq` | `_penalty` |
| $J$ | `loss = data_loss + _penalty(params, weight_decay)` | `loss_and_grads` |
| $\Delta_2 = \frac1n(\hat Y - Y)$ | `delta2 = (Yhat - Y) / n` | `loss_and_grads` |
| $\nabla_{W_2}J = \Delta_2^\top H + \lambda W_2$ | `delta2.T @ cache["H"] + weight_decay * W2` | `loss_and_grads` |
| $\nabla_{b_2}J = \Delta_2^\top\mathbf{1}$ | `delta2.sum(axis=0)` | `loss_and_grads` |
| $\Delta_1 = (\Delta_2 W_2)\odot\varphi'(A)$ | `delta1 = (delta2 @ W2) * act_grad(cache["A"], activation)` | `loss_and_grads` |
| $\nabla_{W_1}J = \Delta_1^\top X + \lambda W_1$ | `delta1.T @ X + weight_decay * params["W1"]` | `loss_and_grads` |
| $\nabla_{b_1}J = \Delta_1^\top\mathbf{1}$ | `delta1.sum(axis=0)` | `loss_and_grads` |
| $\varphi'$ for tanh, ReLU | `1 - np.tanh(A) ** 2`, `(A > 0).astype(A.dtype)` | `act_grad` |

Summing over `axis=0` is the product with $\mathbf{1}$. The code uses $W_2$ untransposed in $\Delta_2 W_2$, as the derivation requires, because the stored $W_2$ is $(k\times m)$.

## 2.6 Numerical details

**Log-sum-exp.** For any constant $c$,

$$
\log\mathrm{softmax}(z)_j = z_j - \log\sum_{l=1}^k e^{z_l} = (z_j - c) - \log\sum_{l=1}^k e^{z_l - c}.
$$

`log_softmax` uses $c = \max_l z_l$ for each row. Computed directly, $e^{z_l}$ overflows in float64 once $z_l \gtrsim 709.8$, and the logarithm of an underflowed sum is $-\infty$. After the shift every exponent is at most $0$ and one equals $0$, so the sum lies in $[1, k]$: nothing overflows, and the logarithm is finite. Terms that underflow to $0$ are negligible relative to the leading $1$. The probabilities $\hat Y$ are recovered as `np.exp(logp)`, so the loss and its gradient use the same computed quantity.

**Precision.** All parameters, data and intermediate arrays are float64; the code keeps the dtype of the parameters, and `init_params` returns float64 arrays. Float32 appears only in the precision study of the gradient check.

**Zero hidden layers.** If `params` contains only `W2` and `b2`, with $W_2 \in \mathbb{R}^{k\times d}$, then `forward` sets $H = X$ and the model is $Z = XW_2^\top + \mathbf{1}b_2^\top$ with $p = k(d+1)$. The same lines compute the loss and the gradients $\nabla_{W_2}J = \Delta_2^\top X + \lambda W_2$ and $\nabla_{b_2}J = \Delta_2^\top\mathbf{1}$, and the $W_1$ branch is skipped. With the squared loss, $J$ is the ridge objective with an unpenalized intercept; with cross-entropy, it is $L_2$-regularized multinomial logistic regression. The linear baselines are therefore evaluated through the same code as the networks.

**Cost.** Counting multiply-adds per example, the forward pass costs $md$ for $XW_1^\top$ and $km$ for $HW_2^\top$, that is $m(d+k)$. A backward pass through a linear layer needs two products of the same size as the forward one, one for the weight gradient and one for the error passed to the layer below; here these are $\Delta_2^\top H$ ($km$) and $\Delta_2W_2$ ($km$) for the output layer, and $\Delta_1^\top X$ ($md$) for the hidden layer. The bound of about $3m(d+k)$ for forward plus backward follows from this "backward is twice forward" rule. It is slightly pessimistic for our network, because the error with respect to the input, $\Delta_1W_1$, is never needed and is not computed; the exact count is $m(2d + 3k)$. Both figures ignore lower-order terms: elementwise activations and their derivatives ($O(m)$ per example), the softmax ($O(k)$), the bias sums, and the weight-decay terms, which cost $O(p)$ per minibatch rather than per example.

## 2.7 Initialization

`nn/init.py` draws the weights with Glorot uniform initialization for tanh, $W_{ij} \sim \mathcal{U}(-r, r)$ with $r = \sqrt{6/(\text{fan-in} + \text{fan-out})}$, and He normal initialization for ReLU, $W_{ij} \sim \mathcal{N}(0, 2/\text{fan-in})$, using the same rule for both layers. Biases are initialized to zero, $W_1$ is drawn before $W_2$ from a generator seeded by the initialization seed, and both weight matrices are multiplied by a scalar `scale` (default $1$), which diagnostic case D3 varies. The zero-hidden-layer model starts from all zeros (`init_linear`), which is harmless because its objective is convex.

Section 3 tests this derivation against finite differences of $J$.
