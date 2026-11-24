"""Reproduce retained figures and assemble the final project report from saved results."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
from analysis.project_completion import generate, read_frozen, markdown_table, number
from analysis.capacity import summarize
from test_eval import training_digest


def sensitivity(completion_records):
    manifest=json.loads(Path('analysis/validation_sensitivity_frozen_runs.json').read_text())
    audit=json.loads(Path('analysis/validation_sensitivity_test_audit.json').read_text())
    rows=[]
    for item in manifest['runs']:
        r=json.loads(Path(item['path']).read_text())
        if training_digest(r)!=item['training_sha256'] or not r.get('test'):raise ValueError('Sensitivity evidence is incomplete')
        if r['test_evaluation']['freeze_commit']!=audit['freeze_commit']:raise ValueError('Sensitivity audit mismatch')
        rows.append(r)
    ref=[r for r in completion_records if r['config']['experiment']=='MEM_synthetic' and r['config']['width']==64 and r['config']['rho']==0]
    paired_ref={(r['config']['data_seed'],r['config']['init_seed']):r for r in ref}
    deltas=[]
    for r in rows:
        a=paired_ref[r['config']['data_seed'],r['config']['init_seed']]
        deltas.append(r['test']['mse']-a['test']['mse'])
    if len(rows)!=6 or len(ref)!=6:raise ValueError('Sensitivity needs all six seed pairs')
    result=dict(audit=audit,reference=summarize(ref,'test','mse'),smaller_validation=summarize(rows,'test','mse'),
                max_abs_test_change=float(np.max(np.abs(deltas))),fixed_hyperparameters=True)
    Path('report/validation_sensitivity_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def write_run_index():
    import csv
    rows=[];seen=set()
    sources=[]
    for manifest in sorted(Path('analysis').glob('*_frozen_runs.json')):
        for item in json.loads(manifest.read_text(encoding='utf-8'))['runs']:
            sources.append((manifest.stem,item['path'].replace('\\','/')))
    sources += [('m5_original',p.as_posix()) for p in sorted(Path('results/m5').glob('*/*.json'))]
    keys=('experiment','task','n','width','lr','weight_decay','rho','baseline','random_features','activation','batch_size','momentum','optimizer','max_epochs','budget_madds','data_seed','init_seed')
    for study,path in sources:
        if path in seen:raise ValueError('Duplicate run-index path')
        seen.add(path);r=json.loads(Path(path).read_text(encoding='utf-8'));c=r['config'];f=r.get('final',{});test=r.get('test') or {}
        rows.append(dict(study=study,path=path,**{k:c.get(k,'') for k in keys},status=r['status'],stop_reason=r['stop_reason'],epochs=r['epochs'],selected_epoch=f.get('selected_epoch',r['epochs']),madds=r['madds'],test_mse=test.get('mse',''),test_ce=test.get('cross_entropy',''),test_accuracy=test.get('accuracy',''),full_config_json=json.dumps(c,sort_keys=True)))
    with Path('report/project_run_index.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return len(rows)


MODEL=r'''
# Model, objective and backpropagation

For a minibatch with $n$ rows, input dimension $d$, hidden width $m$ and output
dimension $k$, the network is

$$A=XW_1^\top+\mathbf{1}b_1^\top,\qquad H=\tanh(A),\qquad Z=HW_2^\top+\mathbf{1}b_2^\top.$$

Here $X$ has shape $n\times d$, $W_1$ is $m\times d$, $W_2$ is $k\times m$,
and biases are broadcast across rows. The parameter count is

$$p=m(d+1)+k(m+1).$$

Thus synthetic regression has $p=22m+1$, while Fashion-MNIST after PCA has
$p=75m+10$. Adding a zero-output-weight hidden unit preserves an existing
function, so the unregularized function classes are nested with width. This
existence statement does not guarantee that SGD finds the best function.
A student of width 16 can express the 16-unit teacher; narrower students may
still approximate it. Parameter counting alone does not guarantee interpolation.

Regression minimizes half-MSE and optional L2 weight decay:

$$\mathcal{L}=\frac{1}{2n}\|Z-Y\|_F^2+
\frac{\lambda}{2}(\|W_1\|_F^2+\|W_2\|_F^2).$$

For classification, $P=\operatorname{softmax}(Z)$ and the data term is
$-n^{-1}\sum_{i,c}Y_{ic}\log P_{ic}$. The implementation uses stable log-softmax.
Biases are not penalized. Reported regression MSE is twice the unpenalized
half-MSE objective. Reported classification CE excludes the penalty.

Let $D_2=(Z-Y)/n$ for regression, or $(P-Y)/n$ for classification. Then

$$D_1=(D_2W_2)\odot(1-H^2),$$

$$\nabla_{W_2}\mathcal L=D_2^\top H+\lambda W_2,\quad
\nabla_{b_2}\mathcal L=\sum_i D_{2,i},$$

$$\nabla_{W_1}\mathcal L=D_1^\top X+\lambda W_1,\quad
\nabla_{b_1}\mathcal L=\sum_i D_{1,i}.$$

These expressions match the shared NumPy implementation. The complete
line-by-line derivation remains in `02_model_and_backprop.md`. Glorot
initialization is motivated by [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html).

For $y=f_*(x)+\epsilon$, independent zero-mean test noise gives

$$\mathbb E[(\hat f(x)-y)^2]=\mathbb E[(\hat f(x)-f_*(x))^2]+\sigma^2.$$

The population excess risk is MSE minus the noise variance. An empirical
finite-test estimate need not obey the population lower bound exactly.
'''

DESIGN=r'''
# Experimental design and statistical protocol

The synthetic teacher is fixed for the entire project: 16 tanh units, $d=20$,
Gaussian inputs and Gaussian target noise with signal-to-noise variance ratio 10.
Fashion-MNIST has ten classes. Images are standardized and reduced to 64 PCA
components, with all preprocessing fitted on the selected training sample only.
Validation uses 1000 synthetic samples or 5000 training images; official held-out
sets contain 20000 synthetic samples and 10000 Fashion-MNIST images.

Each configuration uses three data seeds and two initialization/minibatch-order
seeds. Initializations are averaged within a data seed first. A plotted SD is
the sample SD of those three data-seed means, not a confidence interval.
For paired differences $d_1,d_2,d_3$, the exploratory 95% interval is

$$\bar d\;\pm\;t_{0.975,2}\frac{s_d}{\sqrt{3}},\qquad t_{0.975,2}=4.30265.$$

There are three independent data replications, not six. No multiplicity
correction is implied. The shared statistical module also implements separate
initialization spread and bootstrap resampling at the data-seed level.

Main tanh runs use SGD momentum 0.9, batches of 64 and constant learning rates
chosen per task/width from a validation-only 50-epoch pilot. Those rates are
reused across sample sizes. Selected baselines and penalties are committed
before test evaluation. The original studies are preserved. The additional
completion studies reuse an already-used holdout and are exploratory, not a
new independent confirmatory test. Their own choices and training digests are
still committed before their evaluator run.

Strict convergence requires both relative training-objective improvement below
0.0001 over 50 epochs and full-gradient norm below 0.001 times initialization.
A stopping cap is never labelled convergence. If $C=nm(2d+3k)$ is one full
training gradient pass, SGD's recorded matrix-product cost after $E$ epochs is
$C(1+2E)$. Full-batch GD reuses the preceding gradient and costs $C(1+E)$.
This proxy excludes validation, fit-monitoring forwards, scalar operations,
checkpoint I/O and the ridge cubic solve; elapsed fit time is reported separately.
'''


def build_markdown(core,c,sens,records):
    def fig(name,caption):return f'\n\n![{caption}](figures/{name}){{width=95%}}\n\n'
    aliases={'synthetic_overfit':'Syn overfit','synthetic_balanced':'Syn balanced','fmnist_overfit':'FM overfit','fmnist_balanced':'FM balanced'}
    contrasts=[v['paired_test_change'] for cell in c['regularization'].values() for arm,v in cell.items() if arm!='A']
    lower=sum(v['ci95'][1]<0 for v in contrasts);higher=sum(v['ci95'][0]>0 for v in contrasts)
    fm=c['memorization']['fashion'];first,last=fm[0],fm[-1]
    parts=['''---
title: Neural-Network Capacity and Generalization
author: Project 9 group
date: November 24, 2026
---

# Introduction and research questions

This project implements one-hidden-layer networks in NumPy and studies five
questions: gradient correctness, width/data effects, regularization, random-target
memorization, and diagnosis of poor performance. The main distinction is between
what a model can express, what training finds, and what generalizes.

'''+f'''The original width study improves synthetic training MSE from 0.0837 to 0.0017
while test MSE changes from 0.0874 to 0.1436. The additional fixed-width
Fashion-MNIST learning curve rises from 73.4% to 82.8% test accuracy. In the
completion study, {lower} of eight regularization loss-change intervals lie
strictly below zero and {higher} lie strictly above zero; the remainder include
zero. These are exploratory, unadjusted paired intervals. Fully randomized
Fashion-MNIST labels yield {100*last['metrics']['accuracy']['test']['mean']:.2f}%
clean-label test accuracy despite {last['fit']['fit_count']}/6 models reaching
100% training accuracy. The observed memorization thresholds depend on the
optimizer and finite compute, including a non-monotone width outcome.

The agreed reduced scope keeps F1,F2,F3,F5,F6,F7,F8,F9,F10,F11 and diagnoses
D1,D2,D4,D5,D6. F4, the main ReLU comparison, combined regularization arm D,
additional full-grid/sensitivity arms and H2/F12 are excluded. The requested
Fashion-MNIST size extension and a fixed-validation-size check are included.
''',MODEL]
    grad=json.loads(Path('results/gradcheck_study/study.json').read_text())
    rows=[]
    for task in ('regression','classification'):
        for activation in ('tanh','relu'):
            group=[r for r in grad['baseline'] if r['task']==task and r['activation']==activation]
            rows.append([task,activation,f"{max(r['rel_error']['max'] for r in group):.2e}",f"{sum(r['n_passed'] for r in group)}/40"])
    parts+=['''# Gradient verification

Central finite differences use step 0.00001 on a small network ($d=5,m=3,n=4$),
for regression and classification, with and without L2. Both stacked and each
parameter-block relative errors must be below 0.0000001. All 160 baseline
checks pass; maximum parameter-block error is approximately 3.3e-10.

'''+markdown_table(['Task','Activation','Max stacked error','Checks passed'],rows)+fig('P_gradcheck.png','Step-size reliability study: largest stacked error across draws.')+'''
The measured float64 central-difference safe window covers steps from 0.0001
to approximately 0.000000316. Float32 round-off prevents the same tight tolerance.
ReLU checks reject perturbations crossing an activation kink. Planted bugs test
what the checker detects; a dropped regularizer is unidentifiable when lambda
is zero, and optimizer/minibatch bugs require separate tests. The checker is
necessary evidence for the derivatives, not a proof of the whole pipeline.
''',DESIGN]
    parts+=['# Width and training size against baselines\n\nThe four comparisons change width or training size separately. Full-precision\nmeans, SDs and paired baseline comparisons remain in the numerical summaries.\n']
    parts += [fig('P_width_synthetic.png','Synthetic width sweep, n=1000. Train fit and test prediction give different conclusions.')+'''
At width 256, test MSE is 0.1436, versus random features 0.0897 and ridge
0.0856. Narrow random-feature errors extend to 0.5394 and are therefore listed
in the detailed baseline table rather than compressing this figure's useful
scale. Widening reduces training error but does not ensure better generalization.
''',fig('P_width_fmnist.png','Fashion-MNIST width sweep, n=1000, with identical sampled data and train-fitted preprocessing.')+'''
The highest observed network mean is 79.7617% at width 256, versus logistic
78.60%. Training reaches 100%, leaving a sizeable generalization gap. Means
alone do not establish a clear accuracy advantage. Random features reuse the
network's rate without an independent pilot, which limits feature-learning claims.
''',fig('P_size_synthetic.png','Synthetic size sweep, width 64. The middle observation is retained.')+'''
Network test MSE is 0.1442, 0.1753 and 0.0567 at n=100,1000,10000. The curve
is not monotone on these points. At n=10000 it is below ridge's 0.0835.
Three points do not establish a scaling law or an exact crossover. Larger n
also changes per-epoch cost and can reach the compute ceiling earlier.
''',fig('P_size_fmnist.png','The separately frozen Fashion-MNIST sample-size extension, width 64.')+'''
Accuracy is 73.4250%,79.0917%,81.2400%,82.7533% at n=300,1000,3000,10000.
Network test CE falls from 1.0471 to 0.7720 across endpoints. The accuracy gain
is 9.3283 percentage points, exploratory paired 95% interval [8.0962,10.5605].
The 10000-image model uses 399 epochs under the MAdd ceiling, versus 1000 at
smaller sizes. PCA is refitted at each n, so the result concerns the fitted
pipeline. Original main-network convergence is 0/72, and this extension is 0/24.
''']
    parts+=['# Regularization: weight decay and early stopping\n\nA is unregularized. B uses validation-selected L2. C uses patience 20 and\nrestores the best validation checkpoint, even if the maximum budget arrives\nfirst. Four lambda candidates are run with six seeds each at the same limits\nas the final study. Selected B checkpoints are reused rather than retrained.\n']
    regrows=[];hyper=[];effects=[]
    for cell,arms in c['regularization'].items():
        regrows.append([aliases[cell],number(arms['A']['test']),number(arms['B']['test']),number(arms['C']['test'])])
        task,n,width=__import__('experiments.finish_project',fromlist=['CELLS']).CELLS[cell]
        hyper.append([aliases[cell],n,width,f"{c['selection']['regularization'][cell]['weight_decay']:g}"])
        for arm in ('B','C'):
            d=arms[arm]['paired_test_change'];effects.append([aliases[cell]+' / '+arm,f"{d['mean']:.5f}",f"[{d['ci95'][0]:.5f}, {d['ci95'][1]:.5f}]"])
    parts+=[markdown_table(['Cell','A test loss','B test loss','C test loss'],regrows)+'''

Synthetic losses are MSE and Fashion-MNIST losses are CE. Entries show mean
and one data-seed SD. They are not pooled across tasks or cells.
''']
    for task in ('synthetic','fmnist'):
        parts+=[fig(f'P_reg_{task}.png',task+' overfitting: unpenalized train and validation losses.')]
        parts+=[fig(f'P_norm_{task}.png',task+' overfitting: how the arms change squared weight norms.')]
        parts+=[fig(f'P_reg_effect_{task}.png',task+' paired test-loss effects, B/C minus A.')]
    parts+=['''B's penalized training objective is converted back to unpenalized loss before
comparing it with validation. The full F5 figures preserve individual paths
and C checkpoint markers. In the report-sized mean plots, each arm stops at
common run coverage. C's selected epoch and training work are different
quantities. A validation stop does not imply full-gradient convergence.

The eight paired intervals are exploratory with only three independent data
replications and no multiplicity correction. An interval crossing zero does
not establish a difference; it does not prove an effect exactly zero.
''']
    parts+=['# Memorization versus learning\n\nThe original M5 grid and validation records remain unchanged. New matched\ntrue/random-target studies supply held-out F7/F8 because original M5 models\nwere not available as tracked checkpoints. Rates, seeds and budget limits are\nmatched within the new comparisons. Only training targets are randomized.\n',fig('P_mem_train.png','Synthetic n=1000: ability to fit true and fully randomized targets.'),fig('P_mem_test.png','The same models evaluated on clean held-out targets.')]
    parts+=[f'''A fitted regression model crosses training MSE below 1% of its realized
training-target variance at some epoch. A classification fit reaches 100%
training accuracy. These definitions concern fitting, not strict convergence.
Training labels can be memorized while clean-label test prediction remains poor,
consistent with the distinction investigated by [Zhang et al. (2017)](https://arxiv.org/abs/1611.03530).

For Fashion-MNIST, clean-label test accuracy changes from
{100*first['metrics']['accuracy']['test']['mean']:.2f}% at rho=0 to
{100*last['metrics']['accuracy']['test']['mean']:.2f}% at rho=1.
Random replacement can coincidentally reproduce the old label, so rho is a
replacement fraction rather than a guaranteed fraction of incorrect labels.
''',fig('P_rho_fmnist.png','Fashion-MNIST width 256,n=1000: first fit and clean-label generalization.')]
    noisy=[]
    for r in c['memorization']['regularized_random_targets']:
        noisy.append([aliases[r['cell']],r['arm'],f"{r['lambda_value']:g}",f"{r['fit']['fit_count']}/6",f"{r['metrics']['test']['mean']:.4f}"])
    parts+=['## Selected weight decay on fully randomized targets\n\nE4.3 reuses each clean-validation-selected penalty at rho=1. The unregularized\nand regularized models share target randomization and seed pairs. All 24\nunregularized models reach fit; none of the 24 selected-L2 models reaches the\ncriterion within budget. This finding concerns these penalties and budgets,\nnot the impossibility of memorization.\n\n'+markdown_table(['Cell','Arm','Lambda','Fits','Clean test loss'],noisy)+'\n\nTime-to-fit statistics condition on reaching fit. Non-fitting runs are censored,\nnot assigned zero. Times exclude preprocessing but include the observed checks;\nthey depend on CPU load and are not a hardware-independent cost measure.\n']
    parts+=['# Compute budgets, convergence and controlled diagnoses\n\nM2 compares two fixed SGD ceilings with a separately tuned full-batch GD study\nat synthetic n=1000. Its 114-model freeze is preserved. GD converges for 8/30\nnetworks and all six iterative linear models; wider GD configurations remain\ncapped. Changing GD/SGD also changes rate, momentum and stopping.\n',fig('P_compute_budgets.png','M2 width comparisons under different compute and optimization settings.')]
    d2=c['diagnoses']['D2'];base=d2['base'];more=d2['variants']['more_budget']
    parts+=[f'''At width 64, extra SGD compute changes mean training MSE from
{base['train']['mean']:.5f} to {more['train']['mean']:.5f}, but test MSE from
{base['test']['mean']:.5f} to {more['test']['mean']:.5f}. This separates progress
on training optimization from generalization. D2 also uses a validation-selected
rate treatment ({c['selection']['d2_rate']['lr']:g}) and an equal-compute widening
control. The complete per-run caps and MAdds are retained.
''']
    roles=[['D1','Synthetic width-4 student','Widen to 16/32','Extra epochs/data'],['D2','Too little optimization','More compute / tuned rate','More width at low compute'],['D4','Synthetic overfitting','Regularize / more data','Extra epochs'],['D5','Fashion-MNIST width-2 layer','Widen to 16','Extra epochs'],['D6','Fashion-MNIST overfitting','Regularize / more data','More width']]
    parts+=[markdown_table(['Case','Hypothesis','Intervention','Negative control'],roles)]
    for case in ('D1','D2','D4','D5','D6'):parts+=[fig(f'P_{case}.png',case+' paired changes: the intervention and negative controls are examined together.')]
    parts+=['''D1 widening lowers test MSE, while its extra-step/data intervals include zero.
D5 widening improves test accuracy from 36.3% to 72.9%, but its CE change
interval includes zero. Two hidden units can feed ten logits, so class count
alone does not prove a bottleneck. New D4/D6 effects must likewise be read
with their negative controls, training gradients and recorded stopping reasons.

A beneficial intervention is not proof of a unique cause. Capped optimization,
rate choices and changed work per epoch can confound representation claims.
D2 targets training fit; the other plotted cases use held-out MSE or accuracy.
The full F10 numerical table includes both train and test changes.
''']
    threshold=json.loads(Path('analysis/m5_thresholds.json').read_text())['thresholds']
    tr=[[r['n'],str(r['threshold_bracket']),r['first_passing_width'],'yes' if r['non_monotonic'] else 'no'] for r in threshold]
    parts+=['# Memorization threshold as a capacity ruler\n\nM5 defines the first passing tested width by fitting randomized regression\ntargets in at least five of six paired runs. It searches six widths at n=100,\n300,1000 under a common 4,414,208,000-MAdd ceiling. All 108 attempts finish\nwithout numerical failure. The grid is checked beyond bisection to expose\nnon-monotone pass/fail outcomes.\n\n'+markdown_table(['n','Observed bracket','First passing width','Non-monotone'],tr)+fig('F11.png','Original M5 bracket-based H1 figure, regenerated from its saved threshold summary.')+r'''
At n=1000, width 64 fits in all six runs while width 256 fits in none under
that ceiling. Wider models receive fewer updates. Thus this is an optimizer-
and budget-conditioned first-passing-grid estimate, not a pure architectural
capacity theorem. The bracket midpoints (2.5,10,48) give descriptive slope
0.04659, compared with $1/22=0.04545$. Endpoint choices give slope range
[0.03027,0.06291]. Three coarse brackets and the reversal do not establish a
linear threshold law. Double-descent discussions motivate further study
[Belkin et al. (2019)](https://arxiv.org/abs/1812.11118), but H2/F12 is dropped
here and no universal peak or curve collapse is claimed.
''']
    parts+=['# Limitations and conclusions\n\n'+f'''The completion study has {c['final_attempts']} selected final attempts and
stopping outcomes {c['stop_reasons']}. These outcomes include validation stopping
and capped paths, not just strict convergence. Original M3 has 0/72 main networks
and 0/24 size-extension networks satisfying both convergence conditions.

The fixed-validation-size check changes synthetic validation from 1000 to 200
at n=1000,width64, retaining all training settings and six seed pairs. Maximum
absolute test-MSE change is {sens['max_abs_test_change']:.3g}. Validation does
not update this unregularized model; this is an isolation check, not evidence
that tuning or early stopping is insensitive to validation size.

Only three independent training samples support intervals. The synthetic teacher
is one fixed realization; Fashion-MNIST uses compressed, train-fitted PCA.
Random features have no separate rate pilot. Additional completion experiments
reuse the official test set after earlier study inspection, so their conclusions
are exploratory. Time-to-fit depends on CPU load, and the MAdd measure is a
specified gradient-matrix-product proxy rather than all executed instructions.

Across the retained scope, better fitting does not ensure generalization;
regularization effects depend on the cell; fitting randomized assignments differs
from learning a population relationship; and optimization evidence is necessary
before accepting a representation-only diagnosis. Negative and uncertain
findings are part of the result rather than reasons to alter the tested design.
''']
    audits=[('M2','analysis/m2_test_audit.json'),('M3 original','analysis/m3_test_audit.json'),('M3 size extension','analysis/m3_fmnist_size_test_audit.json'),('Completion','analysis/project_completion_test_audit.json'),('Validation-size check','analysis/validation_sensitivity_test_audit.json')]
    ar=[]
    for label,file in audits:
        r=json.loads(Path(file).read_text());ar.append([label,r['runs_evaluated'],r['freeze_commit'][:12]])
    parts+=['# Appendix: choices, provenance and reproduction\n\n## Selected regularization settings\n\n'+markdown_table(['Cell','Training n','Width','Selected lambda'],hyper)+'\n\nPatience is 20. The original task/width learning rates are reused, except D2\nexplicitly compares its base rate with the frozen low-budget validation choice.\n\n## Paired regularization intervals\n\n'+markdown_table(['Cell / method','Test-loss change','95% paired interval'],effects)+'\n\n## Evaluator freezes\n\n'+markdown_table(['Study','Models scored','Freeze commit prefix'],ar)+'''

Full digests, timestamps, source versions and test checksums are retained in
those audit/manifests. Original M5 H1 is training-side evidence and has no
invented test evaluation; the new matched study supplies held-out F7/F8.
Original raw runs, including failed pilots, are preserved. Model checkpoints,
downloads and PCA caches remain local and ignored by Git.

## Full hyperparameters and per-run outcomes

The [run index](project_run_index.csv) contains every final frozen model and
original M5 record, with its complete config, data/init seeds, learning rate,
penalty, training cap, budget, actual stopping outcome, selected epoch and
held-out metrics where available. It includes the original separate studies;
empty test fields for historical M5 are intentional. The immutable selection
log is `analysis/selection_log.md`; all pilot attempts remain in raw results.

## Scope and contributions

The plan assigns M1 theory/core and D2/final assembly, M2 shared infrastructure
and budgets/test custody, M3 capacity and D1/D5, M4 regularization/statistics and
D4/D6/E4.3, and M5 memorization/H1. Completion integrates the published work and
adds the remaining regularization/statistics/diagnoses, matched held-out models,
reproduction and final assembly. Commit history distinguishes these changes.
H2/F12 and the explicit full-plan extras are excluded rather than incomplete.

## Reproduction

Install the base and report dependencies, then regenerate retained figures,
measured sections and this report from the already-scored records:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-report.txt
python -m analysis.finalize_project
```

The report PDF uses the installed pdflatex engine and the checked-in minimal
LaTeX template. `python -m analysis.figures` reproduces retained figure outputs;
F4/F12 requests report their scope exclusion. Reproduction reads saved metrics,
not downloaded test datasets or model checkpoints. Training-stage commands and
separate freeze/evaluation gates are documented in the completion runbook.
Selection commands intentionally refuse to retune already-scored studies.

## References

- Glorot, X. and Bengio, Y. (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html).
- Zhang, C., Bengio, S., Hardt, M., Recht, B. and Vinyals, O. (2017). [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530).
- Belkin, M., Hsu, D., Ma, S. and Mandal, S. (2019). [Reconciling modern machine learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118).
- [Fashion-MNIST publisher data and checksums](https://github.com/zalandoresearch/fashion-mnist).
- The checked-in project plan, frozen selection logs and actual numerical records provide the experiment-specific evidence in this report.
''']
    text='\n\n'.join(parts)
    text=text.replace('## Selected weight decay on fully randomized targets', r'\Needspace{17\baselineskip}'+'\n\n## Selected weight decay on fully randomized targets')
    text=text.replace('## References', r'\Needspace{14\baselineskip}'+'\n\n## References')
    replacements={'±':r'$\pm$','×':r'$\times$','λ':r'$\lambda$','ρ':r'$\rho$','Δ':r'$\Delta$','σ':r'$\sigma$','−':'-','–':'-','—':'-','’':"'",'“':'"','”':'"','…':'...'}
    for a,b in replacements.items():text=text.replace(a,b)
    return text


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--no-pdf',action='store_true');a=p.parse_args(argv)
    from analysis.complete_capacity import main as capacity
    from analysis import figures
    capacity();completion=generate();records,_,_=read_frozen()
    for f in (figures.f1_gradcheck,figures.f9_budgets,figures.f11_threshold):f()
    write_run_index()
    core=json.loads(Path('report/m3_summary.json').read_text());sens=sensitivity(records)
    from analysis.final_figures import generate as paper_figures
    paper_figures(core,completion,records)
    md=build_markdown(core,completion,sens,records);Path('report/REPORT.md').write_text(md,encoding='utf-8')
    import scipy,matplotlib
    environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__)
    Path('report/environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    if not a.no_pdf:
        import pypandoc
        args=['--pdf-engine=pdflatex','--pdf-engine-opt=--disable-installer','--template=report/project_template.tex','--syntax-highlighting=none','--resource-path=report','--toc','--number-sections']
        pypandoc.convert_file('report/REPORT.md','pdf',outputfile='report/project9_final_report.pdf',extra_args=args)
        pypandoc.convert_file('report/REPORT.md','latex',outputfile='report/project9_final_report.tex',extra_args=['--standalone','--template=report/project_template.tex','--syntax-highlighting=none','--resource-path=report','--toc','--number-sections'])
    print('Generated all retained figures, measured report sections and report/REPORT.md'+('' if a.no_pdf else ' plus final PDF/LaTeX'))

if __name__=='__main__':main()
