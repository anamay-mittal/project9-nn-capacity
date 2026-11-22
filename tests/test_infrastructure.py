"""Integration checks for real data isolation, checkpoints, budgets, and selection gates."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest

from baselines.ridge import fit
from data import synthetic, fmnist
from experiments.run import run, metrics
from experiments.sweep import expand
from nn.init import init_params
from nn.model import loss_and_grads
from nn.optim import train
from test_eval import require_committed, training_digest


def config(tmp_path):
    return dict(experiment="integration", task="synthetic", n=30, n_val=20, width=4,
                activation="tanh", init_scale=1., optimizer="sgd", lr=.01, momentum=.9,
                batch_size=10, weight_decay=0., early_stopping=False, rho=0.,
                random_features=False, stopping="budget", max_epochs=5,
                data_seed=0, init_seed=0, teacher_path=str(tmp_path / "teacher.npz"))


def test_teacher_roundtrip_and_nested_samples(tmp_path):
    path = tmp_path / "teacher.npz"
    teacher = synthetic.ensure_teacher(path)
    restored = synthetic.load_teacher(path)
    for name in teacher["params"]:
        np.testing.assert_array_equal(teacher["params"][name], restored["params"][name])
    small = synthetic.train_val_split(teacher, 10, 3, 15)
    large = synthetic.train_val_split(teacher, 30, 3, 15)
    for i in (0, 1):
        np.testing.assert_allclose(small[i], large[i][:10], rtol=1e-13, atol=1e-14)
    for i in (2, 3):
        np.testing.assert_array_equal(small[i], large[i])
    with pytest.raises(ValueError, match="teacher seed"):
        synthetic.ensure_teacher(path, seed=999)


def test_pca_training_only_and_split_disjoint(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    X, y = rng.integers(256, size=(100, 12), dtype=np.uint8), np.arange(100) % 10
    monkeypatch.setattr(fmnist, "load_raw", lambda split: (X, y))
    monkeypatch.setattr(fmnist, "CACHE_DIR", tmp_path)
    b = fmnist.split_bundle(40, 7, 20, 4)
    assert not set(b["train_indices"]) & set(b["val_indices"])
    np.testing.assert_allclose(b["mean"], (X[b["train_indices"]] / 255).mean(axis=0))
    np.testing.assert_allclose(b["X"].mean(axis=0), 0, atol=1e-12)
    larger = fmnist.split_bundle(60, 7, 20, 4)
    np.testing.assert_array_equal(b["train_indices"], larger["train_indices"][:40])
    np.testing.assert_array_equal(b["val_indices"], larger["val_indices"])
    assert b["Xv"].shape == (20, 4)


def test_test_loader_denies_training_access():
    with pytest.raises(PermissionError, match="test_eval"):
        fmnist.load_raw("test")


def test_ridge_matches_shared_gradient_with_unpenalized_intercept():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 3)) + 2, rng.normal(size=(40, 1)) + 7
    w, b = fit(X, y, .1)
    _, grads = loss_and_grads(dict(W2=w.T, b2=b), X, y, "regression", weight_decay=.1)
    assert max(np.max(np.abs(g)) for g in grads.values()) < 1e-12


def test_runner_checkpoint_resume_and_metrics(tmp_path):
    c = config(tmp_path)
    result = run(c, tmp_path / "results")
    assert result["status"] == "ok", result.get("error")
    assert result["test"] is None
    assert result["epochs"] == 5
    assert all(len(values) == 6 for values in result["curves"].values())
    assert result["final"]["train_mse"] == 2 * result["final"]["train_loss"]
    assert Path(result["checkpoint"]).exists()
    assert run(c, tmp_path / "results") == result
    with pytest.raises(FileExistsError):
        run(c, tmp_path / "results", resume=False)
    changed = deepcopy(result)
    changed["final"]["train_mse"] += 1
    assert training_digest(changed) != training_digest(result)
    changed = deepcopy(result)
    changed["test"] = {"mse": 123}
    assert training_digest(changed) == training_digest(result)


def test_random_features_freeze_hidden_layer(tmp_path):
    c = config(tmp_path)
    c["random_features"] = True
    result = run(c, tmp_path / "results")
    assert result["status"] == "ok", result.get("error")
    initial = init_params(20, 4, 1, rng=np.random.default_rng(0))
    with np.load(result["checkpoint"]) as saved:
        np.testing.assert_array_equal(saved["param_W1"], initial["W1"])
        np.testing.assert_array_equal(saved["param_b1"], initial["b1"])
        assert not np.array_equal(saved["param_W2"], initial["W2"])


@pytest.mark.parametrize("batch_size,momentum,expected_epochs", [
    pytest.param(4, 0.9, 2, id="minibatch-sgd"),
    pytest.param(None, 0.0, 4, id="full-batch-gd"),
])
@pytest.mark.parametrize("budget_madds", [1000, 900], ids=["headroom", "exact-fit"])
def test_budget_counts_updates_and_training_gradient_checks(
        batch_size, momentum, expected_epochs, budget_madds):
    X, Y = np.ones((10, 3)), np.ones((10, 1))
    rng = np.random.default_rng(0)
    params = init_params(3, 2, 1, rng=rng)
    # Each full-dataset gradient costs 10 * 18 MAdds.
    history = train(params, X, Y, "regression", batch_size=batch_size, momentum=momentum,
                    max_epochs=20, rng=rng, budget_madds=budget_madds)
    assert history["epochs"] == expected_epochs
    assert history["madds"] == 900
    assert history["stop_reason"] == "max_budget"


def test_failed_run_is_saved_and_sweep_expands(tmp_path):
    c = config(tmp_path)
    c["rho"] = 2
    result = run(c, tmp_path / "results")
    assert result["status"] == "failed" and "rho" in result["error"]
    assert len(list((tmp_path / "results" / "integration").glob("*.json"))) == 1
    grid = expand(dict(base=c, grid=dict(width=[1, 4], init_seed=[0, 1])))
    assert len(grid) == 4
    assert len({(r["width"], r["init_seed"]) for r in grid}) == 4


def test_test_gate_rejects_untracked_selection(tmp_path):
    path = tmp_path / "not_committed.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="tracked and committed"):
        require_committed([path])
