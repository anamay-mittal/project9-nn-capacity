"""M3 integration must preserve other owners' audit text and frozen evidence."""
import pytest
import json
import numpy as np
from zipfile import ZipFile
from report.restore_m3_chart_sources import restore

from experiments.complete_capacity import ensure_unscored_final_results, update_baseline_log
from analysis.m3_budget_context import paired_change, load_context
from test_eval import training_digest


@pytest.mark.parametrize("next_owner", [
    "<!-- M2 frozen selections begin -->\n## Frozen M2 budget sweep\n\n114 frozen models.\n<!-- M2 frozen selections end -->\n",
    "## M4 regularization selections\n\nKeep these choices unchanged.\n",
])
def test_baseline_log_migrates_legacy_block_without_losing_other_owners(tmp_path, next_owner):
    prefix = "# Selection log\n\nM1 and pilot material stays.\n\n"
    legacy = "<!-- M3 baseline choices -->\n## Frozen M3 baseline penalties\n\nOld M3 choices.\n\n"
    path = tmp_path / "selection_log.md"
    path.write_text(prefix + legacy + next_owner, encoding="utf-8")
    choices = [dict(task="synthetic", n=1000, weight_decay=.01, lr=.03, mean_val_loss=.04)]
    update_baseline_log(choices, 240, path)
    first = path.read_text(encoding="utf-8")
    assert first.startswith(prefix)
    assert first.endswith(next_owner)
    assert "Old M3 choices." not in first
    assert "Frozen 240 final runs" in first
    assert first.index("<!-- M3 baseline choices end -->") < first.index(next_owner)
    update_baseline_log(choices, 240, path)
    assert path.read_text(encoding="utf-8") == first


def test_selection_guard_rejects_evaluated_m3_before_any_write():
    for experiment in ("E2.1", "E2.2", "D1_base", "D5_width16"):
        with pytest.raises(ValueError, match="Keep the frozen selections"):
            ensure_unscored_final_results([dict(config=dict(experiment=experiment), test=dict(mse=.1))])
    ensure_unscored_final_results([dict(config=dict(experiment="E2.1"), test=None)])
    # M2's evaluated models do not mean a separate M3 study has seen its holdout.
    ensure_unscored_final_results([dict(config=dict(experiment="M2_sgd_high"), test=dict(mse=.1))])


def test_generic_selection_cli_does_not_replace_frozen_files(tmp_path, monkeypatch, capsys):
    from experiments import capacity
    manifest = tmp_path / "pilot.json"
    manifest.write_text(json.dumps(dict(configs=[])))
    output, log = tmp_path / "selection.json", tmp_path / "log.md"
    output.write_text("original frozen choice")
    log.write_text("M2 audit remains here")
    monkeypatch.setattr(capacity, "read_results", lambda root: [
        dict(config=dict(experiment="E2.1"), test=dict(mse=.1))])
    with pytest.raises(SystemExit) as error:
        capacity.main(["select", "--manifest", str(manifest), "--output", str(output), "--log", str(log)])
    assert error.value.code == 2
    assert "Keep the frozen selections" in capsys.readouterr().err
    assert output.read_text() == "original frozen choice"
    assert log.read_text() == "M2 audit remains here"


def test_budget_contrast_uses_data_seed_replication():
    low, high = [], []
    for d in range(3):
        for i in range(2):
            config = dict(data_seed=d, init_seed=i)
            value = 1 + d + .2 * i
            low.append(dict(config=config, status="ok", stop_reason="max_budget", test=dict(excess_risk=value)))
            high.append(dict(config=config, status="ok", stop_reason="max_budget", test=dict(excess_risk=value + d + 1)))
    result = paired_change(low, high, "test", "excess_risk")
    assert result["mean"] == pytest.approx(2)
    half = 4.30265272975 / np.sqrt(3)
    assert result["ci95"] == pytest.approx([2 - half, 2 + half])
    high[-1]["config"] = dict(data_seed=3, init_seed=1)
    with pytest.raises(ValueError, match="unpaired seeds"):
        paired_change(low, high, "test", "excess_risk")


def test_budget_context_refuses_modified_training_evidence(tmp_path):
    result = dict(config=dict(experiment="M2_sgd_low", width=64, task="synthetic", n=1000),
                  status="ok", test=dict(excess_risk=.1), final=dict(train_mse=.03))
    digest = training_digest(result)
    result["final"]["train_mse"] = .001
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(runs=[dict(path=str(path), training_sha256=digest)])))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(dict(runs_evaluated=114)))
    with pytest.raises(ValueError, match="changed after freeze"):
        load_context(manifest, audit)


@pytest.mark.parametrize("modified_data", [False, True])
def test_presentation_repair_preserves_genuine_workbook_or_refuses_changed_data(tmp_path, modified_data):
    chart = b'''<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:chart><c:plotArea><c:lineChart><c:ser><c:val><c:numRef><c:f>Sheet1!$A$1</c:f><c:numCache><c:pt idx="0"><c:v>0.04</c:v></c:pt></c:numCache></c:numRef></c:val></c:ser></c:lineChart></c:plotArea></c:chart></c:chartSpace>'''
    relation = b'''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/package" Target="../embeddings/data.xlsx"/></Relationships>'''
    source, candidate, output = (tmp_path / name for name in ("source.pptx", "candidate.pptx", "fixed.pptx"))
    chart_part = "ppt/charts/chart1.xml"
    rel_part = "ppt/charts/_rels/chart1.xml.rels"
    workbook = b"original workbook bytes must survive exactly"
    with ZipFile(source, "w") as z:
        z.writestr(chart_part, chart)
        z.writestr(rel_part, relation)
        z.writestr("ppt/embeddings/data.xlsx", workbook)
        z.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xlsx" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"/></Types>')
    with ZipFile(candidate, "w") as z:
        z.writestr(chart_part, chart.replace(b"0.04", b"0.05") if modified_data else chart)
        z.writestr("ppt/slides/slide8.xml", b"new slide must remain")
        z.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
    if modified_data:
        with pytest.raises(ValueError, match="chart data/formulas changed"):
            restore(source, candidate, output)
        assert not output.exists()
    else:
        assert restore(source, candidate, output) == 1
        with ZipFile(output) as z:
            assert z.read("ppt/embeddings/data.xlsx") == workbook
            assert z.read(chart_part) == chart
            assert z.read(rel_part) == relation
            assert z.read("ppt/slides/slide8.xml") == b"new slide must remain"
            assert b'Extension="xlsx"' in z.read("[Content_Types].xml")
