"""The size extension must preserve fixed controls and validation-only selection."""
from copy import deepcopy
import json

import pytest

from experiments.fmnist_size import (load_design, pilot_configs, select_baselines, final_configs,
                                     source_hashes, FINAL)


def pilot_records(spec):
    return [dict(config=c, status="ok", final=dict(val_loss=c["lr"] + c["weight_decay"]),
                 test=dict(accuracy=1-c["lr"])) for c in pilot_configs(spec)]


def test_extension_design_has_four_sizes_and_96_controlled_final_models():
    spec = load_design()
    selection = select_baselines(spec, pilot_records(spec))
    configs = final_configs(spec, selection)
    assert len(configs) == 96
    assert len(pilot_configs(spec)) == 360
    assert {c["n"] for c in configs} == {300, 1000, 3000, 10000}
    assert {c["width"] for c in configs} == {64}
    assert {c["experiment"] for c in configs} == {FINAL}
    networks = [c for c in configs if "baseline" not in c and not c["random_features"]]
    assert len(networks) == 24
    assert len({c["lr"] for c in networks}) == 1
    assert all(c["weight_decay"] == 0 and not c["early_stopping"] and c["n_val"] == 5000 for c in networks)
    assert {c["budget_madds"] for c in configs} == {80936448000}
    assert all(c["task"] == "fmnist" and c["stopping"] == "convergence" for c in configs)
    prior = json.load(open(spec["baseline_selection"], encoding="utf-8"))
    old = next(c for c in prior["choices"] if c["task"] == "fmnist" and c["n"] == 1000)
    new = next(c for c in selection["choices"] if c["n"] == 1000)
    assert (new["lr"], new["weight_decay"]) == (old["lr"], old["weight_decay"])
    assert new["reused_original_choice"]


def test_extension_selection_ignores_test_and_requires_every_pilot_attempt():
    spec = load_design()
    records = pilot_records(spec)
    first = select_baselines(spec, records)
    for r in records:
        r["test"] = dict(accuracy=r["config"]["lr"])
    assert select_baselines(spec, records)["choices"] == first["choices"]
    with pytest.raises(ValueError, match="incomplete"):
        select_baselines(spec, records[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        select_baselines(spec, records + records[:1])


def test_extension_refuses_test_based_reselection_or_changed_original_sources():
    spec = load_design()
    records = pilot_records(spec)
    selection = select_baselines(spec, records)
    with pytest.raises(ValueError, match="already evaluated"):
        select_baselines(spec, records + [dict(config=dict(experiment=FINAL), test=dict(accuracy=.8))])
    changed = deepcopy(selection)
    changed["source_sha256"] = {}
    with pytest.raises(ValueError, match="changed"):
        final_configs(spec, changed)
    assert selection["source_sha256"] == source_hashes(spec)


def test_extension_analysis_preserves_seed_replication_and_rejects_missing_pairs():
    from analysis.fmnist_size import make_points
    records = []
    for n in load_design()["sizes"]:
        for model in ("network", "random_features", "linear", "constant"):
            for d in range(3):
                for i in range(2):
                    config = dict(n=n, data_seed=d, init_seed=i)
                    if model in ("linear", "constant"):
                        config["baseline"] = model
                    config["random_features"] = model == "random_features"
                    accuracy = .5 + .1*d + .02*i
                    records.append(dict(config=config, status="ok", stop_reason="max_budget", epochs=2, madds=100,
                                        final=dict(train_accuracy=accuracy, train_cross_entropy=1.2),
                                        test=dict(accuracy=accuracy, cross_entropy=1.3), curves=dict(grad_norm=[1, .2])))
    points = make_points(records)
    summary = points[0]["network"]["test"]["accuracy"]
    assert summary["mean"] == pytest.approx(.61)
    assert summary["data_sd"] == pytest.approx(.1)
    assert summary["n_data"] == 3
    with pytest.raises(ValueError, match="six paired"):
        make_points(records[1:])


@pytest.mark.parametrize("tamper", ["training", "audit", "coverage"])
def test_extension_report_refuses_changed_or_incomplete_frozen_evidence(tmp_path, monkeypatch, tamper):
    from analysis import fmnist_size as analysis
    from test_eval import training_digest
    spec = load_design()
    selection = select_baselines(spec, pilot_records(spec))
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    monkeypatch.setattr(analysis, "SELECTION", selection_path)
    items = []
    for index, config in enumerate(final_configs(spec, selection)):
        record = dict(config=config, status="ok", final=dict(train_accuracy=.8), test=dict(accuracy=.7),
                      test_evaluation=dict(freeze_commit="fixture-freeze"))
        path = tmp_path / f"result-{index}.json"
        path.write_text(json.dumps(record))
        items.append(dict(path=str(path), training_sha256=training_digest(record)))
    manifest, audit = tmp_path / "manifest.json", tmp_path / "audit.json"
    manifest.write_text(json.dumps(dict(runs=items)))
    audit.write_text(json.dumps(dict(freeze_commit="fixture-freeze", runs_evaluated=96)))
    assert len(analysis.load_frozen(manifest, audit)[0]) == 96
    if tamper == "training":
        path = tmp_path / "result-0.json"
        record = json.loads(path.read_text())
        record["final"]["train_accuracy"] = .99
        path.write_text(json.dumps(record))
    elif tamper == "audit":
        audit.write_text(json.dumps(dict(freeze_commit="different-freeze", runs_evaluated=96)))
    else:
        manifest.write_text(json.dumps(dict(runs=items[:-1])))
    with pytest.raises(ValueError, match="digest changed|different freeze|Incomplete"):
        analysis.load_frozen(manifest, audit)


def test_extension_source_hashes_survive_git_line_ending_conversion(tmp_path, monkeypatch):
    from experiments import fmnist_size as study
    paths = [tmp_path / name for name in ("design.yaml", "network.json", "baseline.json")]
    for path in paths:
        path.write_bytes(b"first line\nsecond line\n")
    monkeypatch.setattr(study, "DESIGN", paths[0])
    spec = dict(network_selection=str(paths[1]), baseline_selection=str(paths[2]))
    before = study.source_hashes(spec)
    for path in paths:
        path.write_bytes(b"first line\r\nsecond line\r\n")
    assert study.source_hashes(spec) == before
