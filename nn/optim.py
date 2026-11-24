"""Optimizers, the training loop and stopping rules. Owner: M1.

Main experiments: minibatch SGD, momentum 0.9, batch size 64, constant learning
rate chosen per width (plan section 2.3).
Gradient check and convergence-criterion runs: full-batch gradient descent
(batch_size=None, momentum=0).

Convergence (plan section 7.2), both on the full training set:
    - training loss improved by less than 0.01% over the last 50 epochs
    - gradient norm below 1e-3 times its value at initialization
A run that hits the maximum budget is flagged and never called converged.
"""
import numpy as np

from nn.model import loss_and_grads


class SGD:
    """SGD with momentum: v <- momentum * v - lr * g;  params <- params + v.
    step() updates params in place. momentum=0 gives plain gradient descent."""

    def __init__(self, lr, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = {name: np.zeros_like(p) for name, p in params.items()}
        for name in params:
            v = self.velocity[name]
            v *= self.momentum
            v -= self.lr * grads[name]
            params[name] += v


def minibatches(n, batch_size, rng):
    """Yield index arrays covering one shuffled epoch. rng comes from the init seed."""
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def grad_norm(grads):
    """Euclidean norm of all gradients stacked into one vector."""
    return float(np.sqrt(sum(np.sum(g ** 2) for g in grads.values())))


def has_converged(train_losses, grad_norm_now, grad_norm_init,
                  window=50, rel_improvement=1e-4, grad_ratio=1e-3):
    """Apply the convergence criterion of plan section 7.2.

    train_losses[i] is the full-training-set loss after epoch i (index 0 is the
    loss at initialization).
    """
    if len(train_losses) <= window:
        return False
    old, new = train_losses[-window - 1], train_losses[-1]
    improvement = (old - new) / max(abs(old), np.finfo(float).tiny)
    return bool(improvement < rel_improvement and grad_norm_now < grad_ratio * grad_norm_init)


def training_madds(n, d, k, width, batch_size):
    """Return the multiply-add costs of initialization and one complete epoch."""
    per_example = width * (2 * d + 3 * k) if width is not None else 2 * d * k
    initial = n * per_example
    # Full-batch updates reuse the previous gradient. Minibatches compute their own.
    return initial, initial if batch_size is None else 2 * initial


def train(params, X, Y, task, activation="tanh", weight_decay=0.0,
          lr=0.03, momentum=0.9, batch_size=64, max_epochs=1000, rng=None,
          stop_on_convergence=True, trainable=None, callback=None, budget_madds=None):
    """Train `params` in place and return a history dict.

    batch_size=None is full-batch gradient descent. `trainable` restricts the
    update to a subset of parameter names (the random-features baseline passes
    ("W2", "b2")). callback(epoch, params, history) may return True to stop
    (early stopping lives there, so this loop never sees validation data).

    history: train_loss and grad_norm (full training set, index 0 = at
    initialization), epochs, stop_reason in {"converged", "max_budget",
    "callback", "diverged"}.
    """
    n = X.shape[0]
    d, k = X.shape[1], Y.shape[1] if Y.ndim > 1 else 1
    width = params["W1"].shape[0] if "W1" in params else None
    initial_madds, epoch_madds = training_madds(n, d, k, width, batch_size)
    if budget_madds is not None and budget_madds < initial_madds:
        raise ValueError("Compute budget is smaller than the initial full-training gradient")
    rng = np.random.default_rng() if rng is None else rng
    opt = SGD(lr, momentum)
    names = tuple(params) if trainable is None else tuple(trainable)

    def full_batch_stats():
        loss, grads = loss_and_grads(params, X, Y, task, activation, weight_decay)
        return float(loss), grad_norm({k: grads[k] for k in names}), grads

    loss, gnorm, grads = full_batch_stats()
    history = {"train_loss": [loss], "grad_norm": [gnorm], "epochs": 0,
               "stop_reason": "max_budget", "madds": initial_madds}
    gnorm_init = gnorm

    for epoch in range(1, max_epochs + 1):
        if budget_madds is not None and history["madds"] + epoch_madds > budget_madds:
            break
        if batch_size is None:
            opt.step({k: params[k] for k in names}, grads)
        else:
            for idx in minibatches(n, batch_size, rng):
                _, g = loss_and_grads(params, X[idx], Y[idx], task, activation, weight_decay)
                opt.step({k: params[k] for k in names}, g)

        loss, gnorm, grads = full_batch_stats()
        history["train_loss"].append(loss)
        history["grad_norm"].append(gnorm)
        history["epochs"] = epoch
        history["madds"] += epoch_madds

        if not np.isfinite(loss):
            history["stop_reason"] = "diverged"
            break
        if callback is not None and callback(epoch, params, history):
            history["stop_reason"] = "callback"
            break
        if stop_on_convergence and has_converged(history["train_loss"], gnorm, gnorm_init):
            history["stop_reason"] = "converged"
            break
    return history


class EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs and
    restore the best weights (plan section 5.1, arm C; patience fixed at 20)."""

    def __init__(self, patience=20):
        if not isinstance(patience, int) or patience < 1:
            raise ValueError("patience must be a positive integer")
        self.patience = patience
        self.best_loss = float("inf")
        self.best_epoch = None
        self.best_params = None
        self.last_epoch = -1

    def update(self, val_loss, params, epoch):
        """Observe validation only; copy the best state and signal patience exhaustion."""
        if epoch < self.last_epoch or epoch < 0:
            raise ValueError("epochs must be nonnegative and nondecreasing")
        self.last_epoch = epoch
        if np.isfinite(val_loss) and val_loss < self.best_loss:
            self.best_loss, self.best_epoch = float(val_loss), epoch
            self.best_params = {k: v.copy() for k, v in params.items()}
        return self.best_epoch is not None and epoch - self.best_epoch >= self.patience

    def restore(self, params):
        if self.best_params is None:
            raise ValueError("No finite validation checkpoint to restore")
        for key in params:
            params[key][...] = self.best_params[key]
