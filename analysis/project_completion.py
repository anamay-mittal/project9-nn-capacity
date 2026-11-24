"""Frozen completion results, F5/F6/F7/F8/F10, and measured report sections."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from analysis.capacity import summarize, metric
from analysis.stats import paired_difference
from nn.optim import has_converged
from experiments.capacity import config_id
from experiments.finish_project import ROOT, FROZEN, SELECTION, CELLS, final_configs
from test_eval import training_digest

AUDIT=Path('analysis/project_completion_test_audit.json')
OUT=Path('report/figures')
COLORS=dict(A='#2463B5',B='#D47B26',C='#377657')


def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,r))+' |' for r in rows])


def number(s,scale=1):
    return f"{s['mean']*scale:.4f} ± {(s['data_sd'] or 0)*scale:.4f}"


def read_frozen():
    manifest=json.loads(FROZEN.read_text(encoding='utf-8'));audit=json.loads(AUDIT.read_text(encoding='utf-8'))
    selection=json.loads(SELECTION.read_text(encoding='utf-8'))
    expected={config_id(c) for c in final_configs(selection)};seen=set();records=[]
    for item in manifest['runs']:
        r=json.loads(Path(item['path'].replace('\\','/')).read_text(encoding='utf-8'));key=config_id(r['config'])
        if key in seen or key not in expected:raise ValueError('Unexpected or duplicate completion cell')
        seen.add(key)
        if training_digest(r)!=item['training_sha256']:raise ValueError('Training changed after completion freeze')
        if r['status']=='ok' and (not r.get('test') or r.get('test_evaluation',{}).get('freeze_commit')!=audit['freeze_commit']):
            raise ValueError('Completion heldout metrics are absent or have a different freeze')
        records.append(r)
    if seen!=expected or audit['runs_evaluated']!=sum(r['status']=='ok' for r in records):raise ValueError('Incomplete completion evaluation')
    return records,selection,audit


def select(records,experiment=None,**filters):
    return [r for r in records if (experiment is None or r['config']['experiment']==experiment)
            and all(r['config'].get(k)==v for k,v in filters.items())]


def stats(runs,measure):
    task=runs[0]['config']['task']
    result={split:summarize(runs,split,measure) for split in ('train','val','test')}
    result.update(stop_reasons=dict(Counter(r['stop_reason'] for r in runs)),
                  mean_epochs=float(np.mean([r['epochs'] for r in runs])),
                  mean_selected_epoch=float(np.mean([r['final'].get('selected_epoch',r['epochs']) for r in runs])),
                  mean_madds=float(np.mean([r['madds'] for r in runs])),
                  task=task,measure=measure,runs=len(runs))
    evidence=[];ratios=[]
    for r in runs:
        curve=r.get('curves',{});loss=curve.get('train_loss',[]);grad=curve.get('grad_norm',[])
        j=r.get('final',{}).get('selected_epoch',r['epochs'])
        if loss and grad and j < len(loss) and j < len(grad):
            evidence.append(bool(has_converged(loss[:j+1],grad[j],grad[0])))
            if grad[0]:ratios.append(grad[j]/grad[0])
    result['criterion_checked_selected']=len(evidence)
    result['criterion_met_selected']=sum(evidence) if evidence else None
    result['mean_selected_gradient_ratio']=float(np.mean(ratios)) if ratios else None
    if task=='fmnist':result['accuracy']={split:summarize(runs,split,'accuracy') for split in ('train','val','test')}
    return result


def paired(a,b,measure,split='test'):
    sa,sb=summarize(a,split,measure),summarize(b,split,measure)
    if sa['valid_seed_pairs']!=sb['valid_seed_pairs']:raise ValueError('Paired comparison has unequal successful seed pairs')
    mean,low,high=paired_difference(sa['data_seed_means'],sb['data_seed_means'])
    return dict(mean=mean,ci95=[low,high],n_data=sa['n_data'])


def interval(s):
    return f"{s['mean']:.5f} [{s['ci95'][0]:.5f}, {s['ci95'][1]:.5f}]"


def save_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    OUT.mkdir(parents=True,exist_ok=True)
    return plt


def reg_runs(records,cell,arm):
    return [r for r in records if r['config'].get('cell')==cell and r['config'].get('arm')==arm
            and r['config']['experiment'] in ('REG_A','REG_C','REG_B_candidates')]


def unpenalized_curve(r):
    curve=np.asarray(r['curves']['train_loss'],dtype=float)
    lam=r['config'].get('weight_decay',0)
    if lam:
        norm=np.asarray(r['curves']['w1_sqnorm'])+np.asarray(r['curves']['w2_sqnorm'])
        curve=curve-.5*lam*norm[:len(curve)]
    if np.nanmin(curve)<-1e-7:raise ValueError('Unexpected negative unpenalized objective')
    return np.maximum(curve,0)


def plot_regularization(records,selection):
    plt=pyplot();fig,axes=plt.subplots(2,3,figsize=(14,8.2));normfig,normaxes=plt.subplots(2,3,figsize=(14,8.2))
    for row,(cell,task) in enumerate((('synthetic_overfit','Synthetic'),('fmnist_overfit','Fashion-MNIST'))):
        for col,arm in enumerate(('A','B','C')):
            ax,nax=axes[row,col],normaxes[row,col];runs=reg_runs(records,cell,arm)
            lam=selection['regularization'][cell]['weight_decay'] if arm=='B' else 0
            for r in runs:
                tr=unpenalized_curve(r);val=np.asarray(r['curves']['val_loss'],dtype=float)
                ax.plot(tr,color=COLORS[arm],alpha=.25,lw=.7);ax.plot(val,color='#555555',alpha=.25,lw=.7,ls='--')
                norm=np.asarray(r['curves']['w1_sqnorm'])+np.asarray(r['curves']['w2_sqnorm'])
                nax.plot(norm,color=COLORS[arm],alpha=.55,lw=.9)
                if arm=='C':
                    best=r['final']['best_epoch'];ax.scatter(best,val[best],s=23,color=COLORS[arm],zorder=4)
                    nax.scatter(best,norm[best],s=23,color=COLORS[arm],zorder=4)
            limit=min(len(r['curves']['train_loss']) for r in runs)
            mean_tr=np.mean([unpenalized_curve(r)[:limit] for r in runs],axis=0)
            mean_val=np.mean([r['curves']['val_loss'][:limit] for r in runs],axis=0)
            ax.plot(mean_tr,color=COLORS[arm],lw=2,label='Train, unpenalized')
            ax.plot(mean_val,color='#333333',lw=2,ls='--',label='Validation')
            title=f'{task} / {arm}'+(f' / lambda={lam:g}' if arm=='B' else '')
            ax.set_title(title);nax.set_title(title)
            ax.set_ylabel('Half-MSE' if row==0 else 'Cross-entropy');nax.set_ylabel('Squared weight norm W1 + W2')
            for target in (ax,nax):target.set_xlabel('Epoch');target.grid(alpha=.2)
            ax.legend(fontsize=8)
    for figure,name,title in ((fig,'F5_reg_curves.png','F5. Regularization in the two overfitting cells'),
                              (normfig,'F5_weight_norms.png','Weight norms for the same regularization fits')):
        figure.suptitle(title,fontsize=15)
        figure.text(.5,.015,'Six paired attempts per panel. Thin paths show individual fits; bold means stop at common coverage. Dots mark C checkpoints.',ha='center',fontsize=8)
        figure.tight_layout(rect=(0,.04,1,.95));figure.savefig(OUT/name,dpi=165);plt.close(figure)
    fig,axes=plt.subplots(2,2,figsize=(10.5,7.3))
    for ax,cell in zip(axes.flat,CELLS):
        rows=[t for t in selection['regularization_trials'] if t['cell']==cell and t['valid']]
        x=[r['weight_decay'] for r in rows];y=[r['mean_val_loss'] for r in rows]
        sd=[np.std(list(r['data_seed_means'].values()),ddof=1) for r in rows]
        ax.errorbar(x,y,yerr=sd,fmt='o-',capsize=3,color=COLORS['B'])
        chosen=selection['regularization'][cell];ax.scatter([chosen['weight_decay']],[chosen['mean_val_loss']],marker='*',s=130,color='#17352D',zorder=5)
        ax.set_xscale('log');ax.set_xlabel('Weight-decay lambda');ax.set_ylabel('Validation half-MSE' if cell.startswith('synthetic') else 'Validation CE');ax.set_title(cell.replace('_',' '));ax.grid(alpha=.2)
    fig.suptitle('Validation-only penalty selection; bars are one data-seed SD',fontsize=14);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'F5_lambda_selection.png',dpi=165);plt.close(fig)


def regularization(records,selection):
    payload={};rows=[];diffrows=[]
    for cell,(task,n,width) in CELLS.items():
        measure='mse' if task=='synthetic' else 'cross_entropy';payload[cell]={}
        base=reg_runs(records,cell,'A')
        for arm in ('A','B','C'):
            runs=reg_runs(records,cell,arm);s=stats(runs,measure);s['paired_test_change']=paired(runs,base,measure)
            s['lambda']=selection['regularization'][cell]['weight_decay'] if arm=='B' else 0;payload[cell][arm]=s
            rows.append([cell,arm,f"{s['lambda']:g}",number(s['train']),number(s['test']),f"{s['mean_selected_epoch']:.1f}/{s['mean_epochs']:.1f}",interval(s['paired_test_change'])])
            diffrows.append(dict(cell=cell,task=task,n=n,width=width,arm=arm,measure=measure,mean=s['test']['mean'],data_sd=s['test']['data_sd'],
                                 paired_change=s['paired_test_change']['mean'],ci_low=s['paired_test_change']['ci95'][0],ci_high=s['paired_test_change']['ci95'][1],
                                 mean_selected_epoch=s['mean_selected_epoch'],mean_trained_epochs=s['mean_epochs'],mean_madds=s['mean_madds'],
                                 converged=s['stop_reasons'].get('converged',0),capped=s['stop_reasons'].get('max_budget',0),early_stopped=s['stop_reasons'].get('early_stopping',0)))
    plt=pyplot();fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,task in zip(axes,('synthetic','fmnist')):
        current=[r for r in diffrows if r['task']==task and r['arm']!='A']
        for i,r in enumerate(current):
            ax.errorbar(r['paired_change'],i,xerr=[[r['paired_change']-r['ci_low']],[r['ci_high']-r['paired_change']]],fmt='o',capsize=4,color=COLORS[r['arm']])
        ax.axvline(0,color='#777777',ls='--',lw=1);ax.set_yticks(range(len(current)),[r['cell'].split('_')[1]+' / '+r['arm'] for r in current]);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        ax.set_title('Synthetic MSE' if task=='synthetic' else 'Fashion-MNIST cross-entropy');ax.set_xlabel('Test loss change from A (negative is better)')
    fig.suptitle('F6. Paired test effects of weight decay B and early stopping C',fontsize=14)
    fig.text(.5,.01,'95% t intervals over three paired data-seed means; no multiplicity correction. Two initializations are averaged first.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.93));fig.savefig(OUT/'F6_paired_test.png',dpi=170);plt.close(fig)
    save_csv(OUT/'F6_paired_test.csv',diffrows)
    text='''# 6. Regularization: weight decay and early stopping

Four cells cover the reduced overfitting/balanced design on both tasks. A is
unregularized; B selects one L2 penalty per cell from {0.0001,0.001,0.01,0.1}
using validation only; C uses patience 20 and restores the best validation
checkpoint, including when the training cap arrives before patience expires.
Every cell/arm has three data seeds crossed with two initializations. The
original per-width network rates are reused. B candidates are trained under
the same limits as the final study and selected checkpoints are reused.

Train/test entries are unpenalized MSE for synthetic regression and CE for
Fashion-MNIST, with one data-seed SD. Epoch entries are selected / trained;
C may select an earlier checkpoint while charging all work actually performed.
The paired test change is arm minus A, with an exploratory 95% t interval.

'''+markdown_table(['Cell','Arm','Lambda','Train metric','Test metric','Mean epochs selected/trained','Paired test change and CI'],rows)+'''

![F5: training and validation trajectories](figures/F5_reg_curves.png)

F5 compares unpenalized half-MSE or CE, so B's L2 term is removed from its
training-objective trace before comparison with validation loss. Individual
paths show their full observed duration. Bold means stop at common coverage;
C dots mark the actual selected validation checkpoints.

![Weight norms](figures/F5_weight_norms.png)

![Penalty selection](figures/F5_lambda_selection.png)

![F6: paired test changes](figures/F6_paired_test.png)

A negative paired change favors regularization on the reported loss metric.
Intervals containing zero do not establish an effect at three independent
data replications. They do not prove effects are exactly zero. The report
retains all penalties, actual epochs/MAdds and stopping outcomes. Early
stopping is validation selection, not a claim of full-gradient convergence.
The same test set had been used in earlier project stages, so these additional
comparisons are exploratory rather than independent confirmatory tests.
'''
    Path('report/06_regularization.md').write_text(text,encoding='utf-8')
    return payload


def fit_summary(runs):
    fitted=[r for r in runs if r['status']=='ok' and r['final'].get('fit_epoch') is not None]
    def aggregate(key):
        groups={}
        for r in fitted:
            value=r['final']['fit_epoch'] if key=='epochs' else r.get('fit_elapsed_seconds')
            if value is not None:groups.setdefault(r['config']['data_seed'],[]).append(value)
        means=[float(np.mean(v)) for v in groups.values()]
        return dict(mean=float(np.mean(means)) if means else None,data_sd=float(np.std(means,ddof=1)) if len(means)>1 else None,n_data=len(means))
    return dict(fit_count=len(fitted),runs=len(runs),fit_epochs=aggregate('epochs'),fit_seconds=aggregate('seconds'))


def memorization(records,selection):
    plt=pyplot();syn=[];fm=[]
    for width in (1,4,16,64,256):
        for rho in (0.,1.):
            runs=select(records,'MEM_synthetic',width=width,rho=rho);syn.append(dict(width=width,rho=rho,metrics=stats(runs,'mse'),fit=fit_summary(runs)))
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,split in zip(axes,('train','test')):
        for rho,color,label in ((0.,COLORS['A'],'True targets'),(1.,COLORS['B'],'Random training targets')):
            rows=[r for r in syn if r['rho']==rho];x=[r['width'] for r in rows];y=np.array([r['metrics'][split]['mean'] for r in rows]);sd=np.array([r['metrics'][split]['data_sd'] for r in rows])
            ax.plot(x,y,'o-',color=color,label=label);ax.fill_between(x,np.maximum(0,y-sd),y+sd,color=color,alpha=.14)
        ax.set_xscale('log',base=4);ax.set_xticks([1,4,16,64,256],[1,4,16,64,256]);ax.set_xlabel('Hidden width');ax.set_ylabel(('Training' if split=='train' else 'Clean-label test')+' MSE');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('F7. Fitting randomized training targets versus clean-label generalization',fontsize=14)
    fig.text(.5,.01,'Synthetic n=1000; matched task/rate/seed/budget limits. Bands are one data-seed SD, not confidence intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.93));fig.savefig(OUT/'F7_test.png',dpi=170);plt.close(fig)
    for rho in (0.,.5,1.):
        runs=select(records,'MEM_fmnist',rho=rho);fm.append(dict(rho=rho,metrics=stats(runs,'cross_entropy'),fit=fit_summary(runs)))
    fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    for ax,key,label in zip(axes[:2],('fit_epochs','fit_seconds'),('First-fit epoch','Seconds to first fit')):
        y=[r['fit'][key]['mean'] if r['fit'][key]['mean'] is not None else np.nan for r in fm]
        sd=[r['fit'][key]['data_sd'] or 0 for r in fm];ax.errorbar([r['rho'] for r in fm],y,yerr=sd,fmt='o-',capsize=4,color=COLORS['B']);ax.set_ylabel(label)
    y=[r['metrics']['accuracy']['test']['mean']*100 for r in fm];sd=[r['metrics']['accuracy']['test']['data_sd']*100 for r in fm]
    axes[2].errorbar([r['rho'] for r in fm],y,yerr=sd,fmt='o-',capsize=4,color=COLORS['A']);axes[2].axhline(10,ls='--',color='#777777',label='10-class chance');axes[2].set_ylim(0,100);axes[2].set_ylabel('Clean-label test accuracy (%)');axes[2].legend(fontsize=8)
    for ax in axes:ax.set_xticks([0,.5,1]);ax.set_xlabel('Fraction of training labels replaced');ax.grid(alpha=.2)
    fig.suptitle('F8. Fashion-MNIST: fit time and test accuracy against label randomization',fontsize=14)
    fig.text(.5,.01,'Width 256, n=1000, six paired fits per condition. Time statistics condition on fitting; absent fits are censored, never zero.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.93));fig.savefig(OUT/'F8_test.png',dpi=170);plt.close(fig)
    noisy=[];rows=[]
    for cell,(task,n,width) in CELLS.items():
        measure='mse' if task=='synthetic' else 'cross_entropy'
        for arm in ('A','B'):
            runs=select(records,'E4.3',cell=cell,arm=arm);noisy.append(dict(cell=cell,arm=arm,lambda_value=runs[0]['config']['weight_decay'],metrics=stats(runs,measure),fit=fit_summary(runs)))
            item=noisy[-1];rows.append([cell,arm,f"{item['lambda_value']:g}",f"{item['fit']['fit_count']}/6",number(item['metrics']['train']),number(item['metrics']['test'])])
    fmrows=[[r['rho'],f"{r['fit']['fit_count']}/6",'unreached' if r['fit']['fit_epochs']['mean'] is None else f"{r['fit']['fit_epochs']['mean']:.1f}",
             'unreached' if r['fit']['fit_seconds']['mean'] is None else f"{r['fit']['fit_seconds']['mean']:.2f}",number(r['metrics']['accuracy']['test'],100),number(r['metrics']['test'])] for r in fm]
    synrows=[[r['width'],r['rho'],f"{r['fit']['fit_count']}/6",number(r['metrics']['train']),number(r['metrics']['test'])] for r in syn]
    report='''# 7b. Matched memorization experiments with held-out evaluation

The original M5 threshold and validation studies are retained unchanged. Their
models were not available as tracked checkpoints. This completion therefore
trains new matched true/random-target comparisons, freezes the models and
scores them through the same guarded test evaluator. It supplies held-out
F7/F8 without inventing test metrics for historical M5 records.

Synthetic E4.1-style comparisons use n=1000 and widths {1,4,16,64,256}, true
or completely randomized training targets, with the same seeds, per-width
rates, 1000-epoch cap and original task MAdd ceiling. Official test targets
remain clean. A regression fit means MSE below 1% of the realized training
target variance; classification fit means 100% training accuracy at some epoch.

![F7: train and clean-label test error](figures/F7_test.png)

'''+markdown_table(['Width','rho','Fits','Train MSE','Clean test MSE'],synrows)+'''

Fashion-MNIST uses width 256,n=1000,rho in {0,.5,1}, with all six seed pairs.
Rho is the replacement probability; a uniformly replaced class can coincidentally
match the original label. Validation and test labels are never randomized.

![F8: first fit and generalization](figures/F8_test.png)

'''+markdown_table(['rho','Fits','Mean first-fit epoch','Mean first-fit seconds','Test accuracy (%)','Test CE'],fmrows)+'''

Timing excludes download, PCA and setup, but includes the observed training,
fit checks and validation checks. It is hardware/load dependent. Time means
condition on reaching fit; failure to fit is censored, not assigned zero time.

## E4.3: selected weight decay on fully randomized targets

Penalties are selected from clean validation-only regularization candidates,
then reused without strengthening them after inspecting randomized-target or
test outcomes. Lambda=0 and selected lambda share randomization and seed pairs.

'''+markdown_table(['Cell','Arm','Lambda','Fits within budget','Train metric','Clean test metric'],rows)+'''

Synthetic metrics are MSE; Fashion-MNIST metrics are CE. In these four cells,
all 24 unregularized runs reach fit and none of the 24 selected-L2 runs do.
This is a finite-budget outcome for these penalties, not a universal claim
that weight decay makes memorization impossible. Report fit and generalization
separately. H2/F12 stays dropped; the original H1
threshold estimates remain optimizer- and budget-conditioned, including the
n=1000 non-monotonic pass/fail pattern. No new threshold law is inferred here.
'''
    Path('report/07b_heldout_memorization.md').write_text(report,encoding='utf-8')
    return dict(synthetic=syn,fashion=fm,regularized_random_targets=noisy)


def old_case(name):
    rows=[]
    for p in (Path('results/m3_complete')/name).glob('*.json'):
        r=json.loads(p.read_text(encoding='utf-8'));r.pop('curves',None);rows.append(r)
    if len(rows)!=6:raise ValueError('Original diagnosis evidence is incomplete')
    return rows


def diagnoses(records,reg,selection):
    cases={
      'D1':('mse',old_case('D1_base'),{'width16':old_case('D1_width16'),'width32':old_case('D1_width32'),'more_steps':old_case('D1_more_steps'),'more_data':old_case('D1_more_data')}),
      'D2':('mse',select(records,'D2_base'),{k:select(records,'D2_'+k) for k in ('more_budget','tuned_rate','more_width')}),
      'D4':('mse',reg_runs(records,'synthetic_overfit','A'),{'weight_decay':reg_runs(records,'synthetic_overfit','B'),'early_stopping':reg_runs(records,'synthetic_overfit','C'),
          'more_data':select(records,'MEM_synthetic',width=256,rho=0.),'more_steps':select(records,'D4_more_steps')}),
      'D5':('accuracy',old_case('D5_base'),{'width16':old_case('D5_width16'),'more_steps':old_case('D5_more_steps')}),
      'D6':('accuracy',reg_runs(records,'fmnist_overfit','A'),{'weight_decay':reg_runs(records,'fmnist_overfit','B'),'early_stopping':reg_runs(records,'fmnist_overfit','C'),
          'more_data':select(records,'MEM_fmnist',rho=0.),'more_width':select(records,'D6_more_width')})}
    payload={};tab=[];plt=pyplot();fig,axes=plt.subplots(2,3,figsize=(15,8.4))
    for ax,(case,(measure,base,variants)) in zip(axes.flat,cases.items()):
        primary='train' if case=='D2' else 'test';baseline=stats(base,measure)
        item=dict(measure=measure,primary_split=primary,base=baseline,variants={})
        for i,(label,runs) in enumerate(variants.items()):
            s=stats(runs,measure);s['paired_test_change']=paired(runs,base,measure);s['paired_train_change']=paired(runs,base,measure,'train');item['variants'][label]=s
            d=s['paired_train_change'] if primary=='train' else s['paired_test_change']
            scale=100 if measure=='accuracy' else 1
            ax.errorbar(d['mean']*scale,i,xerr=[[(d['mean']-d['ci95'][0])*scale],[(d['ci95'][1]-d['mean'])*scale]],fmt='o',capsize=3,color=COLORS['A'])
            tab.append([case,label,measure,number(s['train'],scale),number(s['test'],scale),interval(s['paired_test_change']),interval(s['paired_train_change'])])
        ax.axvline(0,color='#777777',ls='--',lw=1);ax.set_yticks(range(len(variants)),[k.replace('_',' ') for k in variants]);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        ax.set_title(case+(' / optimization' if case=='D2' else ' / held-out response'))
        ax.set_xlabel(('Train MSE' if case=='D2' else 'Test accuracy (percentage points)' if measure=='accuracy' else 'Test MSE')+' change from base')
        payload[case]=item
    axes.flat[-1].axis('off');axes.flat[-1].text(.02,.9,'F10. Controlled diagnoses\n\nDots: paired mean changes\nBars: exploratory 95% t intervals\n\nD2 targets training optimization.\nOther panels show held-out response.\n\nA cap is never convergence.\nNegative controls must also be examined.',va='top',fontsize=12)
    fig.tight_layout();fig.savefig(OUT/'F10_diagnoses.png',dpi=170);plt.close(fig)
    rows=[]
    for case,item in payload.items():
        rows.append([case,item['measure'],number(item['base']['train'],100 if item['measure']=='accuracy' else 1),number(item['base']['test'],100 if item['measure']=='accuracy' else 1),item['base']['stop_reasons']])
    d2=payload['D2'];a=d2['base'];b=d2['variants']['more_budget']
    text='''# 8b. Controlled diagnoses D1, D2, D4, D5 and D6

D1/D5 retain their original M3 evidence. D2 is the new optimization experiment;
D4/D6 diagnose the two overfitting cells using selected regularization, more
data and negative controls. The same teacher, sampling streams and model code
are used. Seed pairs match within each contrast.

| Case | Suspected cause | Interventions | Negative control |
|---|---|---|---|
| D1 | Synthetic student too narrow | Widen 4 to 16/32 | More epochs, more samples |
| D2 | Too little optimization | Increase compute, validation-selected rate | More width at low compute |
| D4 | Synthetic overfitting | Selected weight decay/early stopping, more samples | More epochs |
| D5 | Fashion-MNIST narrow hidden layer | Widen 2 to 16 | More epochs |
| D6 | Fashion-MNIST overfitting | Selected regularization, more samples | More width |

![F10: paired intervention and control evidence](figures/F10_diagnoses.png)

D2 plots training MSE because optimization targets training fit. Other panels
plot the relevant held-out metric. Higher accuracy is better; lower MSE is
better. Intervals are over three data-seed differences after averaging the two
initializations. Metrics in the table are MSE or accuracy percent, as labelled;
accuracy difference intervals are stored as fractions in the numerical source.

'''+markdown_table(['Case','Base measure','Base train metric','Base test metric','Base stopping outcomes'],rows)+'\n\n'+markdown_table(['Case','Change','Measure','Train metric','Test metric','Test change and 95% CI','Train change and 95% CI'],tab)+f'''

For D2, increasing compute changed mean train MSE from {a['train']['mean']:.5f}
to {b['train']['mean']:.5f}, and test MSE from {a['test']['mean']:.5f} to
{b['test']['mean']:.5f}. The validation-selected low-budget rate is
{selection['d2_rate']['lr']:g}. Better training optimization does not guarantee
better generalization. Rates/penalties are frozen before this test evaluation.

Every diagnosis requires intervention, negative-control and convergence evidence
together. A beneficial intervention alone does not prove a unique cause.
Regularization and more data can help even with optimization remaining. Wider
models at fixed epochs spend more compute; wider models at equal compute get
fewer steps. The D2 width control uses equal MAdds, while D4/D6 data controls
use equal epoch caps. C uses validation stopping. These differences are reported
rather than concealed as pure capacity effects. Original D1/D5 and the new
completion study have separate freeze commits and are not pooled replications.
'''
    Path('report/08b_diagnoses.md').write_text(text,encoding='utf-8')
    return payload


def generate():
    records,selection,audit=read_frozen()
    reg=regularization(records,selection);plot_regularization(records,selection)
    mem=memorization(records,selection);diag=diagnoses(records,reg,selection)
    payload=dict(audit=audit,selection=selection,regularization=reg,memorization=mem,diagnoses=diag,
                 final_attempts=len(records),statuses=dict(Counter(r['status'] for r in records)),
                 stop_reasons=dict(Counter(r['stop_reason'] for r in records)))
    write_json('report/project_completion_summary.json',payload)
    write_json(OUT/'F10_diagnoses.json',diag)
    return payload

if __name__=='__main__':
    p=generate();print(json.dumps(dict(final_attempts=p['final_attempts'],statuses=p['statuses'],freeze=p['audit']['freeze_commit'])))
