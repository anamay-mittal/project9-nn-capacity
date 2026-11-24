"""Contracts for final statistics, checkpoint selection and completion design."""
import numpy as np
import pytest
from analysis.stats import data_seed_means,t_interval,paired_difference,spreads,bootstrap_interval
from nn.optim import EarlyStopping
from experiments.finish_project import initial_configs,choose,later_configs,final_configs


def test_statistics_use_independent_data_means_and_paired_labels():
    means=data_seed_means([1,3,2,4,3,5],[0,0,1,1,2,2])
    assert means==pytest.approx([2,3,4])
    assert t_interval(means)==pytest.approx((3,3-4.30265272975/np.sqrt(3),3+4.30265272975/np.sqrt(3)))
    assert paired_difference({'a':2,'b':3,'c':4},{'a':1,'b':2,'c':3})==pytest.approx((1,1,1))
    with pytest.raises(ValueError):paired_difference({'a':1,'b':2},{'b':1,'c':2})
    with pytest.raises(ValueError):t_interval([1])
    s=spreads([1,3,2,4,3,5],[0,0,1,1,2,2],[0,1,0,1,0,1])
    assert s['between_data_sd']==pytest.approx(1)
    assert s['within_init_sd']==pytest.approx(np.sqrt(2))
    assert bootstrap_interval(np.mean,[1,1,1],rng=7,n_boot=100)==(1,1,1)
    with pytest.raises(ValueError):spreads([1,2],[0,0],[0,0])


def test_early_stopping_restores_an_independent_best_snapshot():
    s=EarlyStopping(2);params={'w':np.array([1.])}
    assert not s.update(2.,params,0)
    params['w'][:]=2
    assert not s.update(1.,params,1)
    params['w'][:]=20
    assert not s.update(1.1,params,2)
    assert s.update(1.2,params,3)
    s.restore(params)
    assert params['w'][0]==2
    assert s.best_epoch==1
    with pytest.raises(ValueError):EarlyStopping(0)


def test_runner_restores_validation_best_even_when_budget_arrives_first(tmp_path,monkeypatch):
    from experiments import run
    params={'W2':np.zeros((1,1)),'b2':np.zeros(1)}
    monkeypatch.setattr(run,'load_training',lambda c:((np.ones((2,1)),np.ones((2,1)),np.ones((2,1)),np.ones((2,1))),{},{}))
    monkeypatch.setattr(run,'init_linear',lambda *a:params)
    monkeypatch.setattr(run,'loss_only',lambda p,*a:float(p['b2'][0]**2))
    def fake_train(p,*a,callback=None,**kw):
        p['b2'][:]=10;callback(1,p,{})
        return dict(train_loss=[1,2],grad_norm=[1,1],epochs=1,madds=100,stop_reason='max_budget')
    monkeypatch.setattr(run,'train',fake_train)
    c=dict(experiment='fixture',task='synthetic',baseline='linear',iterative_linear=True,n=2,width=1,lr=.01,max_epochs=1,
           stopping='budget',data_seed=0,init_seed=0,early_stopping=True,patience=20)
    result=run.run(c,tmp_path)
    assert result['status']=='ok'
    assert result['final']['selected_epoch']==0
    with np.load(result['checkpoint']) as saved:assert saved['param_b2'][0]==0


def test_completion_design_and_validation_only_selection():
    expected=initial_configs();assert len(expected)==264
    records=[dict(config=c,status='ok',final=dict(val_loss=c['weight_decay']+.01*c['lr']),test=None) for c in expected]
    choice=choose(records,expected)
    assert len(later_configs(choice))==72 and len(final_configs(choice))==234
    assert {v['weight_decay'] for v in choice['regularization'].values()}=={.0001}
    assert choice['d2_rate']['lr']==.003
    with pytest.raises(ValueError,match='Incomplete'):choose([r for i,r in enumerate(records) if i!=12],expected)
    records[0]['test']={'mse':0}
    with pytest.raises(ValueError,match='holdouts'):choose(records,expected)
