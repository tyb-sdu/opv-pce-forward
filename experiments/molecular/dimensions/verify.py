"""Independent score verification and clustered intervals, final results stay in the experiment archive."""
import json,hashlib
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
dims=[64,128,256,300,512,1024,2048]
def js(p):return json.loads(p.read_text())
protocol=js(HERE/'protocol.json')
with np.load(ROOT/'inputs_and_split.npz') as f:
    a,b,y,strata=(f[k] for k in ['a','b','y','strata'])
test= y[b]
rows=pd.read_csv(ROOT/'split_assignments.csv')
smiles=pd.read_csv(ROOT/'canonical_smiles.csv',keep_default_na=False)
molidx=pd.MultiIndex.from_frame(smiles)
seen=molidx[b].isin(molidx[a])
assert seen.sum()==1342
original=pd.read_csv(ROOT/'test_predictions.csv')
assert original.sample_id.equals(rows.iloc[b].sample_id.reset_index(drop=True))
np.testing.assert_allclose(original.PCE_max_percent,test,rtol=0,atol=1e-10)
assert set(rows.sample_id.iloc[a]).isdisjoint(rows.sample_id.iloc[b])
assert rows.sample_id.nunique()==7302
predictions=original.copy().rename(columns={'Chemprop_ExtraTrees':'original128','Morgan_ExtraTrees':'Morgan'})
predictions['seen_pair_in_train']=seen
def scores(t,p):
    assert len(t)==len(p) and np.isfinite(p).all()
    return dict(n=len(t),pearson_r=float(pearsonr(t,p).statistic),mae_pce_pp=mean_absolute_error(t,p),rmse=np.mean((t-p)**2)**.5,r2=r2_score(t,p))
def stats(d,folder,epoch,check,policy):
    params=js(folder/'scores.json')
    assert params['dim']==d and params['epoch']==epoch
    raw=pd.read_csv(folder/'test.csv')
    assert raw.sample_id.equals(original.sample_id) and raw.set.eq('test').all()
    assert (raw.doi_group==original.doi_group).all() and (raw.source_excel_row==original.source_excel_row).all()
    np.testing.assert_allclose(raw.pce,test,rtol=0,atol=1e-10)
    pp=raw.predicted.to_numpy()
    evaluated=scores(test,pp)
    for k in evaluated:np.testing.assert_allclose(params[k],evaluated[k],atol=1e-10,rtol=0)
    with np.load(folder/'embeddings.npz') as f:
        train=f['train'];other=f['test'];keep=f['keep']
        assert train.shape==(5841,d*2) and other.shape==(1461,d*2)
        assert np.isfinite(train).all() and np.isfinite(other).all()
        np.testing.assert_array_equal(np.ptp(train,axis=0)>0,keep)
        assert keep.sum()==params['varying'] and keep.sum()+93==params['features']
    assert (folder/'model_extra.joblib').is_file() and (folder/'model_chemprop.pt').is_file()
    key=policy+'_'+str(d)
    predictions[key]=pp
    return dict(policy=policy,dim=d,epoch=epoch,joined=d*2,used=params['varying'],input_columns=params['features'],validation_r=check['pearson_r'],**evaluated,
        params=js(folder/'check.json')['params'],gpu_peak_gb=js(folder/'check.json')['peakGB'],prediction=key,folder=folder.name)
def bootstrap(data):
    # Conditional on the trained models and the frozen test set. Resample papers as clusters.
    group=pd.factorize(original.doi_group)[0];g=group.max()+1
    assert group.min()==0
    names=data.prediction.tolist()+['Morgan','original128']
    p=predictions[names].to_numpy()
    t=test[:,None]
    allstats=np.column_stack((np.ones_like(t),t,t**2,p,p*p,t*p,np.abs(t-p)))
    sums=np.zeros((g,allstats.shape[1]));np.add.at(sums,group,allstats)
    draws=np.random.default_rng(42).multinomial(g,np.ones(g)/g,size=4000)
    mu=draws@sums;mu=mu/mu[:,:1]
    mean_y,ey2=mu[:,1:2],mu[:,2:3]
    mean_p,ep2,eyp,mae=np.split(mu[:,3:],4,axis=1)
    corr=(eyp-mean_y*mean_p)/np.sqrt((ey2-mean_y**2)*(ep2-mean_p**2))
    out=[]
    for row in data.itertuples():
        for reference in [row.policy+'_128','Morgan','original128']:
            if reference not in names or reference==row.prediction:continue
            for stat,values in [('pearson_r',corr),('mae_pce_pp',mae)]:
                diffs=values[:,names.index(row.prediction)]-values[:,names.index(reference)]
                lo,hi=np.quantile(diffs,[.025,.975])
                out.append(dict(policy=row.policy,dim=row.dim,reference=reference,metric=stat,delta=getattr(row,stat)-scores(test,predictions[reference].values)[stat],lo=lo,hi=hi,n_doi=g))
    pd.DataFrame(out).to_csv('paired_differences.csv',index=False)
def main():
    records=[];checks=[]
    for d in dims:
        dest=HERE/str(d)
        if not (dest/'selection.json').exists():continue
        decision=js(dest/'selection.json')
        trials=decision['checks'];best=decision['best']
        assert [t['epoch'] for t in trials]==[8,16,24,32,40]
        assert max(trials,key=lambda t:(t['pearson_r'],-t['mae_pce_pp'],-t['epoch']))==best
        checks.extend([dict(dim=d,**t) for t in trials])
        fix=dest if best['epoch']==40 else HERE/f'fixed40_{d}'
        if (dest/'scores.json').exists():records.append(stats(d,dest,best['epoch'],best,'selected'))
        if (fix/'scores.json').exists():records.append(stats(d,fix,40,trials[-1],'fixed40'))
    tables=pd.DataFrame(records)
    tables.to_csv('comparison.csv',index=False)
    pd.DataFrame(checks).to_csv('inner_validation.csv',index=False)
    predictions.to_csv('predictions.csv',index=False,encoding='utf-8-sig')
    ref=pd.DataFrame([dict(model=m,**scores(test,predictions[m].values)) for m in ('Morgan','original128')])
    ref.to_csv('reference.csv',index=False)
    bootstrap(tables)
    subsets=[]
    for name in tables.prediction.tolist()+['Morgan','original128']:
        for sub,sel in [('seen',seen),('unseen',~seen)]:
            subsets.append(dict(model=name,subset=sub,**scores(test[sel],predictions[name].values[sel])))
    pd.DataFrame(subsets).to_csv('pair_subsets.csv',index=False)
    print('CHECKS',len(a),len(b),int(seen.sum()),len(tables),len(checks),flush=True)
    print(tables[['policy','dim','epoch','used','validation_r','pearson_r','mae_pce_pp','rmse','r2']].round(6).to_string(index=False))
    print(ref.round(6).to_string(index=False))
    if len(records)==14:
        assert len(checks)==35
        print('ALL VERIFIED')
if __name__=='__main__':main()
