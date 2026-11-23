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
