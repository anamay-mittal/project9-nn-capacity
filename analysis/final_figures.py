"""Readable single-column figures for the assembled PDF, from frozen summaries."""
import json
from pathlib import Path
import numpy as np
from analysis.project_completion import reg_runs, unpenalized_curve, OUT, COLORS, pyplot


def finish(fig,name,caption=''):
    if caption:fig.text(.5,.015,caption,ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,1) if caption else (0,0,1,1))
    fig.savefig(OUT/name,dpi=190)
    __import__('matplotlib.pyplot',fromlist=['close']).close(fig)


def generate(core,completion,records):
    plt=pyplot();plt.rcParams.update({'font.size':10,'axes.labelsize':11,'axes.titlesize':11})
    gradient=json.loads(Path('results/gradcheck_study/study.json').read_text())
    fig,ax=plt.subplots(figsize=(6.5,3.8))
    for row in gradient['p1_p2']['pooled']:
        ax.loglog(gradient['settings']['steps'],row['max'],label=row['dtype']+' '+row['scheme'])
    ax.axhline(1e-7,color='#777777',ls='--',lw=1,label='Tolerance')
    ax.set_xlabel('Finite-difference step h');ax.set_ylabel('Maximum stacked relative error');ax.grid(alpha=.2,which='both');ax.legend(fontsize=8)
    finish(fig,'P_gradcheck.png','Per-parameter checks are also required; the report distinguishes the two criteria.')
    sw,fw=core['width']['synthetic'],core['width']['fmnist']
    for task,models in (('synthetic',sw),('fmnist',fw)):
        fig,ax=plt.subplots(figsize=(6.5,3.8));x=[p['width'] for p in models['network']]
        for model,split,color,label in [('network','train','#8CAACB','Network train'),('network','test',COLORS['A'],'Network test'),('linear','test',COLORS['C'],'Linear test')]:
            scale=100 if task=='fmnist' else 1;y=np.array([p[split]['mean']*scale for p in models[model]]);sd=np.array([p[split]['data_sd']*scale for p in models[model]])
            ax.plot(x,y,'o-',color=color,label=label);ax.fill_between(x,np.maximum(0,y-sd),np.minimum(100,y+sd) if task=='fmnist' else y+sd,color=color,alpha=.12)
        if task=='fmnist':
            ax.plot(x,[p['test']['mean']*100 for p in models['random_features']],'o-',color=COLORS['B'],label='Random features');ax.set_ylim(0,100)
        else:ax.axhline(core['noise_variance'],color='#777777',ls='--',label='Noise floor');ax.set_ylim(0,.20)
        ax.set_xscale('log',base=4);ax.set_xticks(x,x);ax.set_xlabel('Hidden width');ax.set_ylabel('Accuracy (%)' if task=='fmnist' else 'MSE');ax.grid(alpha=.2);ax.legend(fontsize=8)
        finish(fig,f'P_width_{task}.png','n=1000; mean and one data-seed SD after averaging initializations.')
    fig,ax=plt.subplots(figsize=(6.5,3.8));x=[p['n'] for p in core['learning']]
    for model,color,label in [('network',COLORS['A'],'Network'),('random_features',COLORS['B'],'Random features'),('linear',COLORS['C'],'Ridge')]:
        y=np.array([p[model]['mean'] for p in core['learning']]);sd=np.array([p[model]['data_sd'] for p in core['learning']]);ax.plot(x,y,'o-',label=label,color=color);ax.fill_between(x,y-sd,y+sd,color=color,alpha=.12)
    ax.axhline(core['noise_variance'],color='#777777',ls='--',label='Noise floor');ax.set_xscale('log');ax.set_xticks(x,[str(v) for v in x]);ax.set_xlabel('Training samples');ax.set_ylabel('Test MSE');ax.legend(fontsize=8);ax.grid(alpha=.2)
    finish(fig,'P_size_synthetic.png','Width 64; recorded optimization caps differ across sample sizes.')
    p=core['fmnist_learning']['points'];fig,ax=plt.subplots(figsize=(6.5,3.8));x=[r['n'] for r in p]
    for model,color,label in [('network',COLORS['A'],'Network'),('random_features',COLORS['B'],'Random features'),('linear',COLORS['C'],'Logistic')]:
        y=np.array([r[model]['test']['accuracy']['mean']*100 for r in p]);sd=np.array([r[model]['test']['accuracy']['data_sd']*100 for r in p]);ax.plot(x,y,'o-',label=label,color=color);ax.fill_between(x,y-sd,y+sd,color=color,alpha=.12)
    ax.set_xscale('log');ax.set_xticks(x,[str(v) for v in x]);ax.set_ylim(0,100);ax.set_xlabel('Training images');ax.set_ylabel('Test accuracy (%)');ax.legend(fontsize=8);ax.grid(alpha=.2)
    finish(fig,'P_size_fmnist.png','Width 64; train-fitted PCA changes with n; this is a separate exploratory extension.')
    for task in ('synthetic','fmnist'):
        cell=task+'_overfit';fig,ax=plt.subplots(figsize=(6.5,3.8));nfig,nax=plt.subplots(figsize=(6.5,3.5))
        for arm in ('A','B','C'):
            runs=reg_runs(records,cell,arm);limit=min(len(r['curves']['train_loss']) for r in runs)
            tr=np.mean([unpenalized_curve(r)[:limit] for r in runs],axis=0);val=np.mean([r['curves']['val_loss'][:limit] for r in runs],axis=0)
            ax.plot(tr,color=COLORS[arm],label=arm+' train');ax.plot(val,color=COLORS[arm],ls='--',label=arm+' val')
            norms=[np.asarray(r['curves']['w1_sqnorm'])+np.asarray(r['curves']['w2_sqnorm']) for r in runs]
            nax.plot(np.mean([v[:limit] for v in norms],axis=0),color=COLORS[arm],label=arm)
        ax.set_xlabel('Epoch');ax.set_ylabel('Half-MSE' if task=='synthetic' else 'Cross-entropy');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
        finish(fig,f'P_reg_{task}.png','A: unregularized; B: selected weight decay; C: early stopping. Means end at common coverage.')
        nax.set_xlabel('Epoch');nax.set_ylabel('Squared weight norm W1 + W2');nax.grid(alpha=.2);nax.legend(fontsize=9)
        finish(nfig,f'P_norm_{task}.png','The trajectories are observed training paths; C selects its best earlier validation checkpoint.')
        fig,ax=plt.subplots(figsize=(6.5,3.6));labels=[]
        for celltype in ('overfit','balanced'):
            cell=task+'_'+celltype
            for arm in ('B','C'):
                d=completion['regularization'][cell][arm]['paired_test_change'];i=len(labels);labels.append(celltype+' / '+arm)
                ax.errorbar(d['mean'],i,xerr=[[d['mean']-d['ci95'][0]],[d['ci95'][1]-d['mean']]],fmt='o',capsize=4,color=COLORS[arm])
        ax.axvline(0,color='#777777',ls='--');ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.set_xlabel('Test loss change from A (negative is better)');ax.grid(axis='x',alpha=.2)
        finish(fig,f'P_reg_effect_{task}.png','Exploratory 95% t intervals over three paired data-seed means.')
    for split in ('train','test'):
        fig,ax=plt.subplots(figsize=(6.5,3.8))
        for rho,color,label in ((0.,COLORS['A'],'True training targets'),(1.,COLORS['B'],'Random training targets')):
            rows=[r for r in completion['memorization']['synthetic'] if r['rho']==rho];x=[r['width'] for r in rows];y=np.array([r['metrics'][split]['mean'] for r in rows]);sd=np.array([r['metrics'][split]['data_sd'] for r in rows]);ax.plot(x,y,'o-',color=color,label=label);ax.fill_between(x,np.maximum(0,y-sd),y+sd,color=color,alpha=.12)
        ax.set_xscale('log',base=4);ax.set_xticks(x,x);ax.set_xlabel('Hidden width');ax.set_ylabel('Training MSE' if split=='train' else 'Clean-label test MSE');ax.grid(alpha=.2);ax.legend(fontsize=8)
        finish(fig,f'P_mem_{split}.png','Synthetic n=1000; matched rate, seeds, architecture and budget limits.')
    rows=completion['memorization']['fashion'];fig,axes=plt.subplots(3,1,figsize=(6.5,8.0))
    for ax,key,label in zip(axes[:2],('fit_epochs','fit_seconds'),('Epoch of first 100% training accuracy','Seconds to first fit')):
        y=[r['fit'][key]['mean'] if r['fit'][key]['mean'] is not None else np.nan for r in rows];sd=[r['fit'][key]['data_sd'] or 0 for r in rows];ax.errorbar([r['rho'] for r in rows],y,yerr=sd,fmt='o-',capsize=4,color=COLORS['B']);ax.set_ylabel(label,fontsize=9)
    axes[2].errorbar([r['rho'] for r in rows],[r['metrics']['accuracy']['test']['mean']*100 for r in rows],yerr=[r['metrics']['accuracy']['test']['data_sd']*100 for r in rows],fmt='o-',capsize=4,color=COLORS['A']);axes[2].axhline(10,ls='--',color='#777777');axes[2].set_ylim(0,100);axes[2].set_ylabel('Clean-label test accuracy (%)')
    for ax in axes:ax.set_xticks([0,.5,1]);ax.set_xlabel('Training-label replacement fraction');ax.grid(alpha=.2)
    finish(fig,'P_rho_fmnist.png','Width 256, n=1000. Time summaries condition on fit and depend on CPU load.')
    for case,item in completion['diagnoses'].items():
        fig,ax=plt.subplots(figsize=(6.5,3.4));labels=[]
        for name,row in item['variants'].items():
            d=row['paired_train_change'] if case=='D2' else row['paired_test_change'];scale=100 if item['measure']=='accuracy' else 1;i=len(labels);labels.append(name.replace('_',' '));ax.errorbar(d['mean']*scale,i,xerr=[[(d['mean']-d['ci95'][0])*scale],[(d['ci95'][1]-d['mean'])*scale]],fmt='o',capsize=4,color=COLORS['A'])
        ax.axvline(0,ls='--',color='#777777');ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        ax.set_xlabel(('Train MSE' if case=='D2' else 'Test accuracy, percentage points' if item['measure']=='accuracy' else 'Test MSE')+' change from base');ax.set_title(case)
        finish(fig,f'P_{case}.png','Paired 95% t intervals. Training caps and negative controls limit causal attribution.')
    rows=core['m2_budget_context']['rows'];fig,ax=plt.subplots(figsize=(6.5,3.8))
    for group,label,color in [('M2_sgd_low','Low SGD',COLORS['A']),('M2_sgd_high','High SGD',COLORS['B']),('M2_gd_convergence','Full-batch GD',COLORS['C'])]:ax.plot([r['width'] for r in rows],[r[group]['mean'] for r in rows],'o-',label=label,color=color)
    ax.set_xscale('log',base=4);ax.set_xticks([1,4,16,64,256],[1,4,16,64,256]);ax.set_xlabel('Width');ax.set_ylabel('Test excess risk');ax.grid(alpha=.2);ax.legend(fontsize=8)
    finish(fig,'P_compute_budgets.png','M2 synthetic n=1000. GD changes rate, momentum and stopping as well as batching.')
