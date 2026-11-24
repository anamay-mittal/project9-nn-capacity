"""Complete the reduced project scope without altering earlier frozen studies."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from experiments.capacity import config_id, read_results, selected_lr, write_manifest
from nn.optim import training_madds
from test_eval import training_digest

ROOT = Path('results/project_completion')
GENERATED = Path('experiments/generated/project_completion')
SELECTION = Path('analysis/project_completion_selection.json')
FROZEN = Path('analysis/project_completion_frozen_runs.json')
DESIGN = Path('docs/project_completion_design.md')
RATES = Path('analysis/m3_learning_rates.json')
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1)
RATE_GRID = (.3, .1, .03, .01, .003)
PAIRS = list(itertools.product(range(3), range(2)))
BUDGETS = dict(synthetic=22027008000, fmnist=80936448000)
LOW, HIGH = 1111808000, 4414208000
CELLS = dict(synthetic_overfit=('synthetic',100,256), synthetic_balanced=('synthetic',1000,64),
             fmnist_overfit=('fmnist',300,256), fmnist_balanced=('fmnist',1000,64))


def source_hashes():
    return {p.as_posix(): hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest()
            for p in (DESIGN, RATES, Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__))}


def configs(experiment, task, n, width, *, lr_width=None, **changes):
    rates=json.loads(RATES.read_text(encoding='utf-8'))
    base=dict(experiment=experiment, task=task, n=n, width=width, activation='tanh', init_scale=1.,
              optimizer='sgd', momentum=.9, batch_size=64, weight_decay=0., early_stopping=False,
              patience=20, rho=0., random_features=False, stopping='convergence', max_epochs=1000,
              budget_madds=BUDGETS[task], lr=selected_lr(rates,task,lr_width or width))
    base.update(changes)
    return [dict(base,data_seed=d,init_seed=i) for d,i in PAIRS]


def budget_epochs(n,width,budget):
    first,epoch=training_madds(n,20,1,width,64)
    return int((budget-first)//epoch)


def initial_configs():
    rows=[]
    for cell,(task,n,width) in CELLS.items():
        rows += configs('REG_A',task,n,width,cell=cell,arm='A')
        rows += configs('REG_C',task,n,width,cell=cell,arm='C',early_stopping=True)
        for lam in PENALTIES:
            rows += configs('REG_B_candidates',task,n,width,cell=cell,arm='B',weight_decay=lam)
    for lr in RATE_GRID:
        rows += configs('D2_rate_pilot','synthetic',1000,64,lr=lr,budget_madds=LOW,
                        max_epochs=budget_epochs(1000,64,LOW),stopping='budget')
    for width,rho in itertools.product((1,4,16,64,256),(0.,1.)):
        rows += configs('MEM_synthetic','synthetic',1000,width,rho=rho,track_fit_time=True,stopping='budget')
    for rho in (0.,.5,1.):
        rows += configs('MEM_fmnist','fmnist',1000,256,rho=rho,track_fit_time=True,stopping='budget')
    rows += configs('D4_more_steps','synthetic',100,256,max_epochs=10000,stopping='budget')
    rows += configs('D6_more_width','fmnist',300,512,lr_width=256,stopping='budget')
    return rows


def choose(records, expected):
    if any(r.get('test') is not None for r in records):
        raise ValueError('Completion holdouts already exist; preserve the frozen choices')
    indexed={}
    for r in records:
        identity=config_id(r['config'])
        if identity in indexed:raise ValueError('Duplicate completion result')
        indexed[identity]=r
    def score(group):
        ids=[config_id(c) for c in group]
        if any(i not in indexed for i in ids):raise ValueError('Incomplete completion pilot')
        runs=[indexed[i] for i in ids]
        valid=all(r['status']=='ok' and r['final'].get('val_loss') is not None and np.isfinite(r['final']['val_loss']) for r in runs)
        by_data={str(d):float(np.mean([r['final']['val_loss'] for r in runs if r['config']['data_seed']==d])) for d in range(3)} if valid else {}
        return dict(valid=valid,data_seed_means=by_data,mean_val_loss=float(np.mean(list(by_data.values()))) if valid else None)
    trials,selected=[],{}
    for cell in CELLS:
        choices=[]
        for lam in PENALTIES:
            group=[c for c in expected if c['experiment']=='REG_B_candidates' and c['cell']==cell and c['weight_decay']==lam]
            row=dict(cell=cell,weight_decay=lam,**score(group));trials.append(row)
            if row['valid']:choices.append(row)
        if not choices:raise ValueError(f'No successful penalty for {cell}')
        selected[cell]=min(choices,key=lambda c:(c['mean_val_loss'],c['weight_decay']))
    rate_trials=[]
    for lr in RATE_GRID:
        group=[c for c in expected if c['experiment']=='D2_rate_pilot' and c['lr']==lr]
        rate_trials.append(dict(lr=lr,**score(group)))
    valid=[r for r in rate_trials if r['valid']]
    if not valid:raise ValueError('No successful D2 rate')
    return dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source_hashes(),
                regularization=selected,regularization_trials=trials,d2_rate=min(valid,key=lambda r:(r['mean_val_loss'],r['lr'])),
                d2_rate_trials=rate_trials,exploratory_completion=True)


def later_configs(selection):
    if selection['source_sha256']!=source_hashes():raise ValueError('Completion design changed after selection')
    rows=[]
    for cell,(task,n,width) in CELLS.items():
        for arm,lam in (('A',0.),('B',selection['regularization'][cell]['weight_decay'])):
            rows += configs('E4.3',task,n,width,cell=cell,arm=arm,weight_decay=lam,rho=1.,
                            track_fit_time=True,stopping='budget')
    for label,width,budget,lr in [('base',64,LOW,None),('more_budget',64,HIGH,None),
                                  ('tuned_rate',64,LOW,selection['d2_rate']['lr']),('more_width',256,LOW,None)]:
        changes=dict(lr_width=64,budget_madds=budget,max_epochs=budget_epochs(1000,width,budget),stopping='budget')
        if lr is not None:changes['lr']=lr
        rows += configs('D2_'+label,'synthetic',1000,width,**changes)
    return rows


def final_configs(selection):
    rows=[c for c in initial_configs() if c['experiment'] not in ('D2_rate_pilot','REG_B_candidates') or
          (c['experiment']=='REG_B_candidates' and c['weight_decay']==selection['regularization'][c['cell']]['weight_decay'])]
    return rows+later_configs(selection)


def freeze(selection):
    rows=[];fingerprints=set()
    for c in final_configs(selection):
        p=ROOT/c['experiment']/f'{config_id(c)}.json';r=json.loads(p.read_text(encoding='utf-8'))
        if r['config']!=c or r.get('test') is not None:raise ValueError('Freeze requires unchanged unscored configs')
        if r['status']=='failed':raise ValueError(f'Inspect the infrastructure failure before freezing: {p}')
        if r['status']=='ok' and hashlib.sha256(Path(r['checkpoint']).read_bytes()).hexdigest()!=r['checkpoint_sha256']:
            raise ValueError('Checkpoint changed')
        fingerprints.add(r.get('source_fingerprint',r.get('m5_timed_fingerprint')))
        rows.append(dict(path=p.as_posix(),training_sha256=training_digest(r)))
    if len({r['path'] for r in rows})!=len(rows) or len(fingerprints)!=1:raise ValueError('Mixed sources or duplicate final attempts')
    payload=dict(created_utc=datetime.now(timezone.utc).isoformat(),runs=rows,source_fingerprint=next(iter(fingerprints)),
                 selection_files=[SELECTION.as_posix(),DESIGN.as_posix(),RATES.as_posix()],exploratory_completion=True)
    FROZEN.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return payload


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('initial','select','later','freeze'))
    args=parser.parse_args(argv)
    if args.stage=='initial':print(write_manifest(initial_configs(),GENERATED/'initial','initial'))
    elif args.stage=='select':
        choice=choose(read_results(ROOT),initial_configs())
        SELECTION.write_text(json.dumps(choice,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print(json.dumps(dict(penalties={k:v['weight_decay'] for k,v in choice['regularization'].items()},d2_rate=choice['d2_rate']['lr'])))
    else:
        selection=json.loads(SELECTION.read_text(encoding='utf-8'))
        if args.stage=='later':print(write_manifest(later_configs(selection),GENERATED/'later','later'))
        else:print(f"Frozen {len(freeze(selection)['runs'])} final models; commit before test evaluation")

if __name__=='__main__':main()
