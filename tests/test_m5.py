"""Small fixtures for M5 fitting, threshold and analysis contracts."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.bisect_width import bisect, fits_training_set
from experiments.m5_study import h1_base_config, h2_handoff, part4_configs
from experiments import m5_timed_run
from analysis.m5 import (h1_summary, h2_exploratory_summary, h2_rows, part4_summary, plot_f7, plot_f8,
                         plot_f11, plot_f12, validate_part4_coverage)


def test_classification_fit_detection_and_failed_runs():
    assert fits_training_set(dict(status="ok", final={"fit_epoch": 7}), "classification")
    assert not fits_training_set(dict(status="ok", final={"fit_epoch": None,
                                                            "train_accuracy": 0.99}), "classification")
    assert fits_training_set(dict(status="ok", final={"train_accuracy": 1.0}), "classification")
    assert not fits_training_set(dict(status="diverged", final={"fit_epoch": 1}), "classification")
    assert not fits_training_set(dict(status="failed", final={"train_accuracy": 1.0}), "classification")


def test_regression_fit_uses_mse_and_target_variance():
    assert fits_training_set(dict(status="ok", final={"train_mse": 0.009,
                                                        "train_target_variance": 1.0}), "regression")
    assert not fits_training_set(dict(status="ok", final={"train_mse": 0.01,
                                                            "train_target_variance": 1.0}), "regression")
    # Half-MSE must not be mistaken for the reported MSE.
    assert not fits_training_set(dict(status="ok", final={"train_loss": 0.001}), "regression")
    assert not fits_training_set(dict(status="ok", final={"train_mse": 0.001}), "regression")


def _base():
    return dict(task="synthetic", lr=0.03, max_epochs=5, budget_madds=10000,
                lr_by_width={"1": 0.03, "2": 0.03, "4": 0.03, "8": 0.03},
                activation="tanh", data_seeds=[0, 1, 2], init_seeds=[0, 1])


def _fake_runner(fit_widths, *, fail_pairs=(), status_fail_pairs=()):
    def runner(config, results_dir):
        fits = config["width"] in fit_widths and (config["data_seed"], config["init_seed"]) not in fail_pairs
        status = "failed" if (config["data_seed"], config["init_seed"]) in status_fail_pairs else "ok"
        return dict(config=deepcopy(config), status=status, stop_reason="max_budget",
                    data_seed=config["data_seed"], init_seed=config["init_seed"],
                    final={"fit_epoch": 2 if fits else None})
    return runner


def test_bisection_5_of_6_bracket_and_nonmonotonic_audit():
    result = bisect(100, _base(), widths=[1, 2, 4, 8], runner=_fake_runner({4, 8}, fail_pairs={(0, 0)}))
    assert result["counts"]["4"]["fit"] == 5
    assert result["counts"]["4"]["passes"]
    assert result["last_failing_width"] == 2
    assert result["first_passing_width"] == 4
    assert result["threshold_bracket"] == [2, 4]
    assert result["threshold_uncertainty"] == 2
    assert result["non_monotonic"] is False
    assert len(result["runs"]) == 24
    assert len(result["seed_pairs"]) == 6


def test_nonmonotonicity_and_no_passing_boundary():
    nonmonotone = bisect(100, _base(), widths=[1, 2, 4, 8], runner=_fake_runner({4}))
    assert nonmonotone["non_monotonic"]
    assert nonmonotone["first_passing_width"] == 4
    no_pass = bisect(100, _base(), widths=[1, 2, 4], runner=_fake_runner(set()))
    assert no_pass["bracket_status"] == "no_passing_width_in_grid"
    assert no_pass["first_passing_width"] is None
    assert no_pass["threshold_bracket"] is None


def test_failed_attempts_count_as_nonfits_and_grid_must_return_records():
    result = bisect(100, _base(), widths=[1],
                    runner=_fake_runner({1}, status_fail_pairs={(0, 0)}))
    assert result["counts"]["1"]["fit"] == 5
    assert result["counts"]["1"]["failed"] == 1
    assert result["counts"]["1"]["passes"]
    with pytest.raises(ValueError, match="one result record"):
        bisect(100, _base(), widths=[1], runner=lambda config, root: None)
    with pytest.raises(ValueError, match="pass_rule"):
        bisect(100, _base(), pass_rule=(4, 6), widths=[1], runner=_fake_runner({1}))


def test_bisection_rejects_missing_config_or_bad_scope():
    def wrong_result(config, _):
        return dict(config=dict(config, width=config["width"] + 1), status="ok", final={})
    with pytest.raises(ValueError, match="different configuration"):
        bisect(100, _base(), widths=[1], runner=wrong_result)
    with pytest.raises(ValueError, match="M2-approved"):
        bisect(100, {k: v for k, v in _base().items() if k != "budget_madds"}, widths=[1])


def test_frozen_rates_only_and_h2_handoff():
    selection = {("synthetic", m): 0.03 for m in (1, 4, 16, 32, 64, 256)}
    selection.update({("fmnist", m): 0.03 for m in (1, 4, 16, 64, 256)})
    configs = part4_configs(selection)
    assert len(configs) == 3 * 6
    assert {c["rho"] for c in configs if c["experiment"] == "E4.2"} == {0.0, 0.5, 1.0}
    assert all(c["task"] == "fmnist" and c["width"] == 256 for c in configs)
    assert all(c["data_seed"] in (0, 1, 2) and c["init_seed"] in (0, 1) for c in configs)
    thresholds = [dict(n=100, threshold_bracket=[4, 16]),
                  dict(n=300, threshold_bracket=[16, 32]),
                  dict(n=1000, threshold_bracket=[32, 64])]
    handoff = h2_handoff(thresholds, selection)
    assert not handoff["missing"]
    assert all(len({c["width"] for c in handoff["configs"] if c["n"] == n}) == 4
               for n in (100, 300, 1000))
    assert all(c["experiment"] == "M3_H2" and c["weight_decay"] == 0 for c in handoff["configs"])
    assert h1_base_config(selection)["budget_madds"] == 4_414_208_000
    assert h2_handoff([dict(n=100, threshold_bracket=None)], selection)["missing"]


def test_h1_slope_and_h2_normalization():
    thresholds = [dict(n=100, threshold_bracket=[4, 8]),
                  dict(n=300, threshold_bracket=[12, 16]),
                  dict(n=1000, threshold_bracket=[40, 64])]
    summary = h1_summary(thresholds)
    assert summary["estimated_slope"] > 0
    assert summary["bracket_slope"][0] < summary["bracket_slope"][1]
    records = [dict(config=dict(experiment="M3_H2", task="synthetic", n=100, width=8),
                    status="ok", data_seed=0, init_seed=0, test={"mse": 1.2})]
    rows = h2_rows(records, thresholds)
    assert rows[0]["normalized_width"] == pytest.approx(8 / (4 * 8) ** .5)
    assert rows[0]["error"] == 1.2


def _figure_records():
    records = []
    for experiment, task, widths, rhos in (("E2.1", "synthetic", [1, 4, 16, 64, 256], [0]),
                                            ("M5_H1_n1000", "synthetic", [1, 4, 16, 64, 256], [1]),
                                            ("E4.2", "fmnist", [256], [0, .5, 1])):
        for width in widths:
            for rho in rhos:
                for data_seed in range(3):
                    for init_seed in range(2):
                        records.append(dict(config=dict(experiment=experiment, task=task, n=1000,
                                                        width=width, rho=rho),
                                            status="ok", stop_reason="max_budget", data_seed=data_seed,
                                            init_seed=init_seed,
                                            final=(dict(train_mse=1.0 + rho, val_mse=1.2 + rho,
                                                        fit_epoch=5)
                                                   if task == "synthetic" else
                                                   dict(train_cross_entropy=1.0 + rho,
                                                        val_cross_entropy=1.2 + rho,
                                                        train_accuracy=1.0 if rho == 0 else 0.5,
                                                        val_accuracy=0.8 - 0.5 * rho,
                                                        fit_epoch=5 if rho else None)),
                                            fit_elapsed_seconds=3.0 if rho else None,
                                            test=None))
    for n in (100, 300, 1000):
        for width in (4, 16):
            for data_seed in range(3):
                for init_seed in range(2):
                    records.append(dict(config=dict(experiment="M3_H2", task="synthetic", n=n,
                                                    width=width), status="ok", data_seed=data_seed,
                                        init_seed=init_seed, final={"val_mse": 1.0},
                                        test={"mse": 1.1 + width / 100}))
    return records


def test_part4_groups_and_figures_from_fixtures(tmp_path):
    records = _figure_records()
    assert validate_part4_coverage(records)
    summary = part4_summary(records)
    assert any(r["experiment"] == "E4.2" and r["rho"] == 1 for r in summary)
    assert plot_f7(records, tmp_path, split="val").exists()
    assert plot_f8(records, tmp_path, split="val").exists()
    thresholds = [dict(n=100, threshold_bracket=[4, 8]),
                  dict(n=300, threshold_bracket=[8, 16]),
                  dict(n=1000, threshold_bracket=[16, 32])]
    assert plot_f11(thresholds, tmp_path).exists()
    assert plot_f12(records, thresholds, tmp_path, split="test").exists()
    assert plot_f12(records, thresholds, tmp_path, split="val", experiments=("E2.1",),
                    exploratory=True).exists()
    exploratory = h2_exploratory_summary(records, thresholds)
    assert exploratory["status"] == "exploratory_partial"
    assert exploratory["missing_training_sizes"] == [100, 300]
    assert exploratory["summaries"][0]["runs"] == 6
    with pytest.raises(ValueError, match="Test metric"):
        plot_f7([dict(r, test=None) for r in records if r["config"]["experiment"] == "M5_H1_n1000"],
                tmp_path, split="test")


def test_m5_timed_runner_writes_fit_timing_without_shared_runner(tmp_path, monkeypatch):
    import numpy as np

    X = np.asarray([[-1.0, 0.0], [1.0, 0.0], [-0.8, 0.2], [0.8, -0.2]])
    Y = np.eye(2)[[0, 1, 0, 1]]
    monkeypatch.setattr(m5_timed_run, "load_training",
                        lambda config: ((X, Y, X, Y), {}, {}))
    config = dict(experiment="E4.2", task="fmnist", n=4, width=2, activation="tanh",
                  init_scale=1.0, optimizer="sgd", lr=0.03, momentum=0.9,
                  batch_size=2, weight_decay=0.0, early_stopping=False, patience=20,
                  rho=0.0, random_features=False, stopping="budget", max_epochs=2,
                  budget_madds=100000, data_seed=0, init_seed=0)
    result = m5_timed_run.run(config, tmp_path)
    assert result["status"] == "ok"
    assert result["data_seed"] == 0 and result["init_seed"] == 0
    assert result["final"]["fit_epoch"] is None or result["final"]["fit_epoch"] >= 0
    assert result["fit_elapsed_seconds"] is None or result["fit_elapsed_seconds"] >= 0
    assert Path(result["checkpoint"]).exists()
    assert m5_timed_run.run(config, tmp_path) == result
