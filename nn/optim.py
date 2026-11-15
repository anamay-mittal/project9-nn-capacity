"""Optimizers and stopping rules. Owner: M1 (with M2 for the runner hooks).

Main experiments: minibatch SGD, momentum 0.9, batch size 64, constant learning
rate chosen per width (plan section 2.3).
Gradient check and convergence-criterion runs: full-batch gradient descent.

Convergence (plan section 7.2), both on the full training set:
    - training loss improved by less than 0.01% over the last 50 epochs
    - gradient norm below 1e-3 times its value at initialization
A run that hits the maximum budget is flagged and never called converged.
"""
import numpy as np


class SGD:
    """SGD with momentum. step() updates params in place."""

    def __init__(self, lr, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = None

    def step(self, params, grads):
        raise NotImplementedError("M1: SGD.step")


def minibatches(n, batch_size, rng):
    """Yield index arrays covering one shuffled epoch. rng comes from the init seed."""
    raise NotImplementedError("M1: minibatches")


def grad_norm(grads):
    """Euclidean norm of all gradients stacked into one vector."""
    raise NotImplementedError("M1: grad_norm")


def has_converged(train_losses, grad_norm_now, grad_norm_init,
                  window=50, rel_improvement=1e-4, grad_ratio=1e-3):
    """Apply the convergence criterion of plan section 7.2."""
    raise NotImplementedError("M1: has_converged")


class EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs and
    restore the best weights (plan section 5.1, arm C; patience fixed at 20)."""

    def __init__(self, patience=20):
        self.patience = patience

    def update(self, val_loss, params, epoch):
        """Return True when training should stop."""
        raise NotImplementedError("M4: EarlyStopping.update")
