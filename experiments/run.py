"""Train one config, persist immutable results/checkpoints; never load test data."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import yaml

from data import synthetic, fmnist
from experiments.capacity import config_id
from nn.init import init_params, init_linear
from nn.model import loss_only, log_softmax, forward
from nn.optim import train, EarlyStopping


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def source_fingerprint():
    digest = hashlib.sha256()
    for directory in ("nn", "data", "baselines", "experiments"):
        for path in sorted(Path(directory).rglob("*.py")):
            digest.update(path.as_posix().encode())
            digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def metrics(params, X, Y, task, activation="tanh"):
    Z, _ = forward(params, X, activation)
    if task == "regression":
        mse = float(np.mean((Z - Y) ** 2))
        return dict(loss=mse / 2, mse=mse, metric=mse)
    ce = float(-np.sum(Y * log_softmax(Z)) / len(X))
    accuracy = float(np.mean(Z.argmax(axis=1) == Y.argmax(axis=1)))
    return dict(loss=ce, cross_entropy=ce, accuracy=accuracy, metric=accuracy)


def load_training(config):
    if config["task"] == "synthetic":
        teacher = synthetic.ensure_teacher(config.get("teacher_path", "data/teacher.npz"), config.get("teacher_seed", 2026))
        arrays = synthetic.train_val_split(teacher, config["n"], config["data_seed"], config.get("n_val", 1000))
        return arrays, {}, dict(noise_variance=teacher["noise_variance"], teacher_seed=teacher["seed"])
    if config["task"] != "fmnist":
        raise ValueError("task must be synthetic or fmnist")
    bundle = fmnist.split_bundle(config["n"], config["data_seed"], config.get("n_val", 5000))
    prep = {key: bundle[key] for key in ("mean", "scale", "components")}
    return tuple(bundle[key] for key in ("X", "Y", "Xv", "Yv")), prep, {}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def run(config, results_dir="results", resume=True):
    """One result per full config. Existing attempts, including failures, are retained."""
    config = dict(config)
    if config.get("stopping", "convergence") not in ("budget", "convergence"):
        raise ValueError("stopping must be budget or convergence")
    if config.get("lr", 0) <= 0 or config.get("max_epochs", 0) <= 0:
        raise ValueError("Positive lr and max_epochs are required")
    identity = config_id(config)
    directory = Path(results_dir) / config["experiment"]
    path = directory / f"{identity}.json"
    fingerprint = source_fingerprint()
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if not resume:
            raise FileExistsError(f"Refusing to overwrite an existing attempt: {path}")
        if previous["config"] != config or previous.get("source_fingerprint") != fingerprint:
            raise ValueError(f"Stale results for {identity}: config/source changed. Use a new results root.")
        return previous
    started = time.perf_counter()
    result = dict(config=config, git_commit=git_commit(), source_fingerprint=fingerprint,
                  data_seed=config["data_seed"], init_seed=config["init_seed"], status="failed",
                  stop_reason=None, epochs=0, madds=0, curves={}, final={}, test=None)
    try:
        (X, Y, Xv, Yv), prep, metadata = load_training(config)
        result.update(metadata)
        task = "regression" if config["task"] == "synthetic" else "classification"
        activation, lam = config.get("activation", "tanh"), config.get("weight_decay", 0)
        rng = np.random.default_rng(config["init_seed"])
        rho = config.get("rho", 0)
        if not 0 <= rho <= 1:
            raise ValueError("rho must be in [0,1]")
        if rho:
            label_rng = np.random.default_rng(np.random.SeedSequence([config["data_seed"], 301]))
            mask = label_rng.random(len(Y)) < rho
            Y = Y.copy()
            if task == "regression":
                replacement = label_rng.normal(float(Y.mean()), float(Y.std()), size=Y.shape)
            else:
                replacement = np.eye(Y.shape[1])[label_rng.integers(Y.shape[1], size=len(Y))]
            Y[mask] = replacement[mask]
        name = config.get("baseline", config.get("model", "network"))
        name = {"ridge": "linear", "logistic": "linear", "mean": "constant", "majority": "constant"}.get(name, name)
        if name not in ("network", "linear", "constant"):
            raise ValueError("Use baseline linear/constant or random_features: true")
        params = (init_params(X.shape[1], config["width"], Y.shape[1], activation, rng, config.get("init_scale", 1))
                  if name == "network" else init_linear(X.shape[1], Y.shape[1]))
        curves = {"val_loss": [], "w1_sqnorm": [], "w2_sqnorm": []}
        fit_epoch = None
        best_val, best_epoch = float("inf"), 0
        stopper = EarlyStopping(config.get("patience", 20)) if config.get("early_stopping", False) else None

        def observe(epoch, current, history):
            nonlocal fit_epoch, best_val, best_epoch
            val = float(loss_only(current, Xv, Yv, task, activation))
            curves["val_loss"].append(val)
            curves["w1_sqnorm"].append(float(np.sum(current.get("W1", np.zeros(0)) ** 2)))
            curves["w2_sqnorm"].append(float(np.sum(current["W2"] ** 2)))
            if val < best_val:
                best_val, best_epoch = val, epoch
            if rho and fit_epoch is None:
                m = metrics(current, X, Y, task, activation)
                if m.get("accuracy") == 1 or (task == "regression" and m["mse"] < 0.01 * float(Y.var())):
                    fit_epoch = epoch
            return stopper.update(val, current, epoch) if stopper else False

        if name == "linear" and task == "regression" and not config.get("iterative_linear", False):
            from baselines.ridge import fit
            w, b = fit(X, Y, lam)
            params = dict(W2=w.T, b2=np.asarray(b).reshape(-1))
            history = dict(train_loss=[loss_only(params, X, Y, task, activation, lam)],
                           grad_norm=[0.0], epochs=0, stop_reason="closed_form", madds=0)
            observe(0, params, history)
        elif name == "constant":
            params["b2"][:] = Y.mean(axis=0) if task == "regression" else np.log(np.maximum(Y.mean(axis=0), 1e-12))
            history = dict(train_loss=[loss_only(params, X, Y, task, activation)],
                           grad_norm=[0.0], epochs=0, stop_reason="constant", madds=0)
            observe(0, params, history)
        else:
            observe(0, params, {})
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                history = train(params, X, Y, task, activation, lam, lr=config["lr"],
                                momentum=0 if config.get("optimizer") == "gd" else config.get("momentum", 0.9),
                                batch_size=None if config.get("optimizer") == "gd" else config.get("batch_size", 64),
                                max_epochs=config["max_epochs"], rng=rng,
                                stop_on_convergence=config.get("stopping", "convergence") == "convergence",
                                trainable=("W2", "b2") if config.get("random_features", False) else None,
                                callback=observe, budget_madds=config.get("budget_madds"))
            if stopper:
                if history["stop_reason"] == "callback":
                    history["stop_reason"] = "early_stopping"
                if stopper.best_params is not None:
                    stopper.restore(params)
        curves.update(train_loss=history["train_loss"], grad_norm=history["grad_norm"])
        while len(curves["val_loss"]) < len(curves["train_loss"]):
            for key in ("val_loss", "w1_sqnorm", "w2_sqnorm"):
                curves[key].append(float("nan"))
        result.update(curves=curves, epochs=history["epochs"], madds=history["madds"], stop_reason=history["stop_reason"])
        finite = all(np.all(np.isfinite(p)) for p in params.values()) and np.isfinite(history["train_loss"][-1])
        result["status"] = "ok" if finite else "diverged"
        if finite:
            final = dict(best_epoch=best_epoch, fit_epoch=fit_epoch,
                         selected_epoch=best_epoch if stopper else history["epochs"],
                         trained_to_epoch=history["epochs"])
            for split, x, y in (("train", X, Y), ("val", Xv, Yv)):
                final.update({f"{split}_{key}": value for key, value in metrics(params, x, y, task, activation).items()})
            if activation == "relu" and "W1" in params:
                A = X @ params["W1"].T + params["b1"]
                final["dead_unit_share"] = float(np.mean(np.mean(A > 0, axis=0) < 0.01))
            else:
                final["dead_unit_share"] = None
            result["final"] = final
            checkpoint = Path(results_dir) / "checkpoints" / config["experiment"] / f"{identity}.npz"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(checkpoint, **{f"param_{k}": v for k, v in params.items()},
                                **{f"prep_{k}": v for k, v in prep.items()})
            result["checkpoint"] = str(checkpoint)
            result["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    result["wall_seconds"] = time.perf_counter() - started
    result = _json_safe(result)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    result = run(load_config(args.config), args.results)
    print(json.dumps({key: result[key] for key in ("status", "epochs", "stop_reason", "wall_seconds")}))
    if result["status"] == "failed":
        parser.exit(1, result["error"] + "\n")


if __name__ == "__main__":
    main()
