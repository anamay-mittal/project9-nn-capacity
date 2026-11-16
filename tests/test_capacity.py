"""Scientific invariants for M3; fixtures are not experimental evidence."""
from copy import deepcopy
import json

import numpy as np
import pytest
import yaml

from experiments.capacity import (load_spec, pilot_configs, main_configs, diagnostic_configs,
    dense_configs, config_id, select_learning_rates, write_manifest, update_selection_log, execute)
from analysis.capacity import summarize, metric, plot_capacity, diagnosis_summary


@pytest.fixture
def spec():
    return load_spec()


@pytest.fixture
def selection(spec):
    return {"choices": [dict(task=task, width=m, lr=0.03, mean_val_loss=1.0)
                        for task in spec["tasks"]
                        for m in sorted(set(spec["widths"] + spec["diagnostic_widths"][task]))]}


def result(config, value=1.0):
    regression = config["task"] == "synthetic"
    return dict(config=deepcopy(config), status="ok", epochs=config["max_epochs"],
                stop_reason="max_budget", git_commit="fixture-not-scientific-evidence",
                noise_variance=0.1 if regression else None,
                final=dict(train_loss=value / 2 if regression else value,
                           val_loss=value / 2 if regression else value,
                           train_metric=value if regression else 0.7,
                           val_metric=value if regression else 0.6),
                test=dict(mse=value, accuracy=0.6, cross_entropy=value))


def test_reduced_scope_and_shared_cell(spec, selection):
    configs = main_configs(spec, selection, 200)
    assert len(configs) == 72
    assert len({config_id(c) for c in configs}) == 72
    shared = [c for c in configs if c["task"] == "synthetic" and c["n"] == 1000 and c["width"] == 64]
    assert len(shared) == 6
    assert all(c["experiment"] == "E2.1" for c in shared)
    assert all(c["weight_decay"] == 0 and not c["early_stopping"] and c["stopping"] == "convergence"
               for c in configs)


def test_pilot_includes_diagnostic_widths_and_distinct_lr_files(spec, tmp_path):
    configs = pilot_configs(spec, 40)
    assert len(configs) == 360
    assert {c["width"] for c in configs if c["task"] == "synthetic"} == {1, 4, 16, 32, 64, 256}
    assert {c["width"] for c in configs if c["task"] == "fmnist"} == {1, 2, 4, 16, 64, 256}
    path = write_manifest(configs, tmp_path, "pilot")
    assert len(list(tmp_path.glob("*.yaml"))) == 360
    manifest = json.loads(path.read_text())
    example = manifest["configs"][0]
    assert yaml.safe_load((tmp_path / f"{config_id(example)}.yaml").read_text()) == example
    assert config_id(example) != config_id(dict(example, lr=0.001))
    assert config_id(example) != config_id(dict(example, max_epochs=41))


def small_pilot(spec):
    spec = deepcopy(spec)
    spec.update(tasks=["synthetic"], widths=[4], learning_rates=[0.1, 0.03],
                diagnostic_widths={"synthetic": []})
    return pilot_configs(spec, 10)


def test_selection_uses_validation_only_and_all_seeds(spec):
    configs = small_pilot(spec)
    records = [result(c, 2 if c["lr"] == 0.1 else 1) for c in configs]
    # A tempting test score must have no influence on selection.
    for r in records:
        r["test"] = {"mse": 0 if r["config"]["lr"] == 0.1 else 1000000}
    selected = select_learning_rates(configs, records)
    assert selected["choices"][0]["lr"] == 0.03
    assert selected["trials"][0]["data_seed_means"] == {"0": 0.5, "1": 0.5, "2": 0.5}
    records[0]["test"] = None
    assert select_learning_rates(configs, records)["choices"] == selected["choices"]


def test_selection_rejects_missing_duplicate_and_invalid_candidates(spec):
    configs = small_pilot(spec)
    records = [result(c) for c in configs]
    with pytest.raises(ValueError, match="incomplete"):
        select_learning_rates(configs, records[:-1])
    with pytest.raises(ValueError, match="Duplicate result"):
        select_learning_rates(configs, records + [records[0]])
    records[0]["status"] = "diverged"
    selected = select_learning_rates(configs, records)
    assert selected["choices"][0]["lr"] == 0.03
    assert not next(t for t in selected["trials"] if t["lr"] == 0.1)["valid"]
    for r in records:
        r["epochs"] = 9  # unfinished budget; even a finite loss cannot win
    with pytest.raises(ValueError, match="All pilot rates failed"):
        select_learning_rates(configs, records)


def test_diagnoses_hold_rate_fixed_and_have_controls(spec, selection):
    selection = deepcopy(selection)
    for c in selection["choices"]:
        if c["width"] == 16:
            c["lr"] = 0.1
    configs = diagnostic_configs(spec, selection, 100, extra_n=20000)
    for case in ("D1", "D5"):
        runs = [c for c in configs if c["experiment"].startswith(case)]
        assert {c["lr"] for c in runs} == {0.03}
        assert {c["max_epochs"] for c in runs if c["experiment"].endswith("more_steps")} == {1000}
        assert all(c["stopping"] == "budget" for c in runs)
    assert len([c for c in configs if c["experiment"] == "D1_more_data"]) == 6
    with pytest.raises(ValueError, match="n > 10000"):
        diagnostic_configs(spec, selection, 100, extra_n=10000)


def test_dense_sweep_requires_piloted_widths(spec, selection):
    assert len(dense_configs(spec, selection, 100, [4, 16], [100, 300, 1000])) == 36
    with pytest.raises(ValueError, match="frozen pilot rate"):
        dense_configs(spec, selection, 100, [8], [100])


def test_aggregation_and_metric_scale(spec):
    configs = small_pilot(spec)[:6]
    records = [result(c, value) for c, value in zip(configs, [1, 3, 5, 7, 9, 11])]
    summary = summarize(records, "train", "mse")
    assert summary["mean"] == 6
    assert summary["data_sd"] == 4
    assert summary["data_seed_means"] == {"0": 2, "1": 6, "2": 10}
    assert summary["init_sd"] == pytest.approx(np.sqrt(2))
    assert metric(records[0], "train", "mse") == 1  # not half-MSE loss 0.5
    records[0]["test"] = None
    with pytest.raises(ValueError, match="Test metrics absent"):
        metric(records[0], "test", "mse")
    with pytest.raises(ValueError, match="Duplicate seed"):
        summarize(records + [records[0]], "train", "mse")


def write_records(path, records):
    path.mkdir(exist_ok=True)
    for i, record in enumerate(records):
        (path / f"run_{i}.json").write_text(json.dumps(record), encoding="utf-8")


def part2_records(spec, selection):
    records = []
    configs = main_configs(spec, selection, 100)
    for c in configs:
        value = 0.5 + c["data_seed"] * 0.05 + c["init_seed"] * 0.01
        records.append(result(c, value))
        records.append(result(dict(c, random_features=True), value + 0.1))
    for task in spec["tasks"]:
        for n in (spec["synthetic_sizes"] if task == "synthetic" else [1000]):
            base = next(c for c in configs if c["task"] == task and c["n"] == n)
            for d in spec["data_seeds"]:
                for i in spec["init_seeds"]:
                    baseline = result(dict(base, baseline="linear", weight_decay=0.01, data_seed=d, init_seed=i), 0.8)
                    baseline["final"].update(train_cross_entropy=0.8, val_cross_entropy=0.8)
                    records.append(baseline)
    return records


def test_figures_and_shared_learning_curve_cell(spec, selection, tmp_path):
    source, output = tmp_path / "results", tmp_path / "figures"
    records = part2_records(spec, selection)
    write_records(source, records)
    for kind in ("F2", "F3"):
        path = plot_capacity(kind, source, output)
        assert path.stat().st_size > 10000
        assert path.with_suffix(".csv").exists()
    import csv
    with open(output / "F3_test.csv", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {int(row["x"]) for row in rows if row["model"] == "network"} == {100, 1000, 10000}
    # A missing test evaluation must never silently fall back to validation.
    records[0]["test"] = None
    write_records(source, records)
    with pytest.raises(ValueError, match="Test metrics absent"):
        plot_capacity("F2", source, output)
    assert plot_capacity("F2", source, output, split="val").exists()


def test_final_figures_reject_missing_cells_and_mixed_budgets(spec, selection, tmp_path):
    records = part2_records(spec, selection)
    source = tmp_path / "results"
    write_records(source, records[:-1])
    with pytest.raises(ValueError, match="Incomplete seed grid"):
        plot_capacity("F2", source, tmp_path / "figures")
    # Restore the missing file, then introduce an incompatible optimizer budget.
    records[0]["config"]["max_epochs"] = 999
    write_records(source, records)
    with pytest.raises(ValueError, match="Mixed Part 2 max_epochs"):
        plot_capacity("F2", source, tmp_path / "figures")


def test_diagnosis_pairing_and_confound_detection(spec, selection, tmp_path):
    configs = diagnostic_configs(spec, selection, 100)
    records = [result(c, 1.0 if c["experiment"].endswith("base") else 0.5) for c in configs]
    source = tmp_path / "results"
    write_records(source, records)
    path = diagnosis_summary(source, tmp_path / "diagnoses.json")
    summary = json.loads(path.read_text())
    diff = summary["cases"]["D1_width16"]["paired_difference_from_base"]
    assert diff["mean"] == -0.5
    assert diff["ci95"] == [-0.5, -0.5]
    for r in records:
        if r["config"]["experiment"] == "D1_width16":
            r["config"]["lr"] = 0.1
    write_records(source, records)
    with pytest.raises(ValueError, match="Confounded diagnosis"):
        diagnosis_summary(source, tmp_path / "diagnoses.json")


def test_selection_log_preserves_other_members(spec, tmp_path):
    configs = small_pilot(spec)
    selected = select_learning_rates(configs, [result(c) for c in configs])
    log = tmp_path / "selection_log.md"
    log.write_text("# Selection log\n\nM4 content stays.\n", encoding="utf-8")
    update_selection_log(selected, log)
    update_selection_log(selected, log)
    text = log.read_text(encoding="utf-8")
    assert "M4 content stays." in text
    assert text.count("<!-- M3 pilot selections begin -->") == 1


def test_runner_dependency_is_an_error_not_a_skipped_test(monkeypatch, spec):
    import experiments.run
    def stub(config):
        raise NotImplementedError("M2")
    monkeypatch.setattr(experiments.run, "run", stub)
    with pytest.raises(RuntimeError, match="M2's shared runner"):
        execute(small_pilot(spec)[:1])
