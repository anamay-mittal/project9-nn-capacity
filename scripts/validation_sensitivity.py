"""The original plan's fixed-hyperparameter validation-size sensitivity check."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.capacity import config_id, write_manifest
from experiments.finish_project import initial_configs
from test_eval import training_digest
ROOT=Path('results/validation_sensitivity')
MANIFEST=Path('analysis/validation_sensitivity_frozen_runs.json')
DESIGN=Path('docs/validation_sensitivity_design.md')

def configs():
    return [dict(c,experiment='VALIDATION_size',n_val=200) for c in initial_configs()
            if c['experiment']=='MEM_synthetic' and c['width']==64 and c['rho']==0]

def freeze():
    rows=[]
    for c in configs():
        p=ROOT/c['experiment']/f'{config_id(c)}.json';r=json.loads(p.read_text(encoding='utf-8'))
        if r['config']!=c or r['status']!='ok' or r.get('test') is not None:raise ValueError('Sensitivity record must be complete and unscored')
        if hashlib.sha256(Path(r['checkpoint']).read_bytes()).hexdigest()!=r['checkpoint_sha256']:raise ValueError('Sensitivity checkpoint changed')
        rows.append(dict(path=p.as_posix(),training_sha256=training_digest(r)))
    payload=dict(runs=rows,selection_files=[DESIGN.as_posix(),'scripts/validation_sensitivity.py','analysis/m3_learning_rates.json'],exploratory_completion=True)
    MANIFEST.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    return payload

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','freeze'));a=p.parse_args()
    if a.stage=='prepare':print(write_manifest(configs(),'experiments/generated/validation_sensitivity','validation_sensitivity'))
    else:print(f"Frozen {len(freeze()['runs'])} sensitivity models; commit before evaluation")
if __name__=='__main__':main()
