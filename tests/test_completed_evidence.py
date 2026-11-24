"""Integrity of the delivered scored evidence and independent replication statistics."""
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.stats import t
from analysis.project_completion import read_frozen, reg_runs
from analysis.capacity import metric


def test_final_evidence_has_complete_seed_pairs_and_unscored_unused_pilots():
    records,_,audit=read_frozen()
    assert len(records)==audit['runs_evaluated']==234
    assert all(r['status']=='ok' for r in records)
    selected={Path(item['path']).stem for item in json.loads(Path('analysis/project_completion_frozen_runs.json').read_text())['runs']}
    unused=[json.loads(p.read_text()) for p in Path('results/project_completion').glob('*/*.json') if p.stem not in selected]
    assert len(unused)==102
    assert all(r.get('test') is None for r in unused)
    assert {r['config']['experiment'] for r in unused}=={'D2_rate_pilot','REG_B_candidates'}


def test_report_paired_intervals_recompute_from_independent_data_samples():
    records,_,_=read_frozen()
    summary=json.loads(Path('report/project_completion_summary.json').read_text())
    for cell,arms in summary['regularization'].items():
        measure='mse' if cell.startswith('synthetic') else 'cross_entropy'
        base=reg_runs(records,cell,'A')
        for arm in ('B','C'):
            runs=reg_runs(records,cell,arm)
            differences=[]
            for seed in range(3):
                a=[metric(r,'test',measure) for r in runs if r['config']['data_seed']==seed]
                b=[metric(r,'test',measure) for r in base if r['config']['data_seed']==seed]
                assert len(a)==len(b)==2
                differences.append(np.mean(a)-np.mean(b))
            half=t.ppf(.975,2)*np.std(differences,ddof=1)/np.sqrt(3)
            reported=arms[arm]['paired_test_change']
            assert reported['mean']==pytest.approx(np.mean(differences))
            assert reported['ci95']==pytest.approx([np.mean(differences)-half,np.mean(differences)+half])


def test_early_stop_final_metrics_match_the_actual_selected_epoch():
    records,_,_=read_frozen()
    stopped=[r for r in records if r['config']['experiment']=='REG_C']
    assert len(stopped)==24
    for r in stopped:
        j=r['final']['selected_epoch'];curve=r['curves']['val_loss']
        assert j==int(np.argmin(curve))
        assert j<=r['epochs']==r['final']['trained_to_epoch']
        assert r['final']['val_loss']==pytest.approx(curve[j])
        assert r['final']['train_loss']==pytest.approx(r['curves']['train_loss'][j])
