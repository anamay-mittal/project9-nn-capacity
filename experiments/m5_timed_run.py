"""M5 runner that adds first-fit wall time while reusing shared infrastructure.

This owns only the small experiment orchestration needed to observe fit time.
Data preparation, model initialization, metrics, forward/backpropagation and
the optimizer loop are reused from M2/M1 modules. It never loads test data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

from experiments.capacity import config_id
from experiments.run import _json_safe, git_commit, load_training, metrics, source_fingerprint
from nn.init import init_params
from nn.model import forward, loss_only
from nn.optim import train


def _fingerprint():
    return source_fingerprint()


def run(config, results_dir="results/m5"):
    """Run one immutable config and record first-fit epoch and elapsed time."""
    config = dict(config)
    identity = config_id(config)
    directory = Path(results_dir) / config["experiment"]
    path = directory / f"{identity}.json"
    fingerprint = _fingerprint()
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("config") != config or previous.get("m5_timed_fingerprint") != fingerprint:
            raise ValueError(f"Refusing to reuse incompatible M5 result: {path}")
        return previous

    wall_started = time.perf_counter()
    result = dict(config=config, git_commit=git_commit(), m5_timed_fingerprint=fingerprint,
                  data_seed=config["data_seed"], init_seed=config["init_seed"],
                  status="failed", stop_reason=None, epochs=0, madds=0,
                  curves={}, final={}, test=None)
    try:
        (X, Y, Xv, Yv), prep, metadata = load_training(config)
        result.update(metadata)
        task = "regression" if config["task"] == "synthetic" else "classification"
        activation = config.get("activation", "tanh")
        lam = config.get("weight_decay", 0.0)
        rho = float(config.get("rho", 0.0))
        if not 0.0 <= rho <= 1.0:
            raise ValueError("rho must be in [0,1]")
        if rho:
            label_rng = np.random.default_rng(np.random.SeedSequence([config["data_seed"], 301]))
            mask = label_rng.random(len(Y)) < rho
            Y = Y.copy()
            replacement = (label_rng.normal(float(Y.mean()), float(Y.std()), size=Y.shape)
                           if task == "regression" else
                           np.eye(Y.shape[1])[label_rng.integers(Y.shape[1], size=len(Y))])
            Y[mask] = replacement[mask]

        rng = np.random.default_rng(config["init_seed"])
        params = init_params(X.shape[1], config["width"], Y.shape[1], activation, rng,
                             config.get("init_scale", 1.0))
        curves = {"val_loss": [], "w1_sqnorm": [], "w2_sqnorm": []}
        fit_epoch, fit_elapsed_seconds = None, None
        training_started = None

        def observe(epoch, current, history):
            nonlocal fit_epoch, fit_elapsed_seconds
            val = float(loss_only(current, Xv, Yv, task, activation))
            curves["val_loss"].append(val)
            curves["w1_sqnorm"].append(float(np.sum(current["W1"] ** 2)))
            curves["w2_sqnorm"].append(float(np.sum(current["W2"] ** 2)))
            if fit_epoch is None:
                current_metrics = metrics(current, X, Y, task, activation)
                fitted = (current_metrics.get("accuracy") == 1.0 if task == "classification"
                          else current_metrics["mse"] < 0.01 * float(Y.var()))
                if fitted:
                    fit_epoch = int(epoch)
                    fit_elapsed_seconds = (0.0 if epoch == 0 else
                                           float(time.perf_counter() - training_started))
            return False

        training_started = time.perf_counter()
        observe(0, params, {})
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            history = train(
                params, X, Y, task, activation, lam, lr=config["lr"],
                momentum=0 if config.get("optimizer") == "gd" else config.get("momentum", 0.9),
                batch_size=None if config.get("optimizer") == "gd" else config.get("batch_size", 64),
                max_epochs=config["max_epochs"], rng=rng,
                stop_on_convergence=config.get("stopping", "convergence") == "convergence",
                callback=observe, budget_madds=config.get("budget_madds"))

        curves.update(train_loss=history["train_loss"], grad_norm=history["grad_norm"])
        while len(curves["val_loss"]) < len(curves["train_loss"]):
            for key in ("val_loss", "w1_sqnorm", "w2_sqnorm"):
                curves[key].append(float("nan"))
        result.update(curves=curves, epochs=history["epochs"], madds=history["madds"],
                      stop_reason=history["stop_reason"])
        finite = (all(np.all(np.isfinite(p)) for p in params.values())
                  and np.isfinite(history["train_loss"][-1]))
        result["status"] = "ok" if finite else "diverged"
        if finite:
            final = dict(best_epoch=history["epochs"], fit_epoch=fit_epoch, train_target_variance=float(Y.var()))
            for split, x, y in (("train", X, Y), ("val", Xv, Yv)):
                final.update({f"{split}_{key}": value
                              for key, value in metrics(params, x, y, task, activation).items()})
            result["final"] = final
            result["fit_elapsed_seconds"] = fit_elapsed_seconds
            checkpoint = Path(results_dir) / "checkpoints" / config["experiment"] / f"{identity}.npz"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(checkpoint,
                                **{f"param_{k}": v for k, v in params.items()},
                                **{f"prep_{k}": v for k, v in prep.items()})
            result["checkpoint"] = str(checkpoint)
            result["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc())
    result["wall_seconds"] = time.perf_counter() - wall_started
    result = _json_safe(result)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return result
