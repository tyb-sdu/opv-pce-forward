"""Evaluate only locked outer samples. Paired uncertainty by DOI and material sensitivity summaries."""
from pathlib import Path
import sys,hashlib,json,math
import pandas as pd,numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
from rdkit import Chem
P=Path(__file__).resolve().parent
def js(f):return json.loads(Path(f).read_text())
cfg=js('protocol.json')
assert hashlib.sha256(Path('assignment.csv').read_bytes()).hexdigest()==cfg['split']
for fn,meta in zip(['normalized.xlsx','recent.xlsx'],cfg['sources']):
    assert hashlib.sha256((P.parent/'data'/fn).read_bytes()).hexdigest()==meta['sha256']
df=pd.read_csv('assignment.csv')
s=pd.read_csv('canonical.csv',keep_default_na=False)
Y=np.load('labels.npz')['y'];strata=np.load('labels.npz')['strata']
a,b,u=[np.load('locked.npz')[k] for k in 'abu']
assert np.array_equal(np.sort(np.r_[a,b,u]),np.arange(len(Y)))
assert (len(a),len(b),len(u))==(5400,1350,552)
for part,r in [('train',a),('test',b),('excluded',u)]:
    assert np.array_equal(np.flatnonzero(df.set==part),r)
ctx=np.load('context_arrays.npz')
ti,vi=map(np.sort,train_test_split(a,test_size=.15,stratify=strata[a],random_state=43))
assert np.array_equal(ctx['inner'],ti) and np.array_equal(ctx['val'],vi)
assert not set(b)&set(np.r_[ctx['inner'],ctx['val']])
assert ctx['train'].shape==(len(a),78) and ctx['test'].shape==(len(b),78)
assert not set(df.iloc[a].doi_group)&set(df.iloc[b].doi_group)
smset=lambda t:set(s.iloc[t].values.ravel())
assert not smset(a)&smset(b)
def connectivity(t):
    return {Chem.MolToSmiles(Chem.MolFromSmiles(sm),isomericSmiles=False) for sm in smset(t)}
assert not connectivity(a)&connectivity(b)
# Also report fingerprint equivalence due to folding / limited radius, without using similarities.
fp=np.load('morgan.npy').reshape(len(Y),2,1024)
byteset=lambda r: {row.tobytes() for row in fp[r].reshape(-1,1024)}
audit=dict(train=len(a),test=len(b),excluded=len(u),smiles_intersections=0,ignoring_stereochemistry_intersections=0,paper_intersections=0,
           exact_same_1024_bit_patterns_despite_different_molecules=len(byteset(a)&byteset(b)))
for t in ['Donor','Acceptor']:
    for r in ['Donor','Acceptor']:
        audit[t+'train_'+r+'test']=len(set(s[t].iloc[a])&set(s[r].iloc[b]))
assert all(v==0 for k,v in audit.items() if 'train_' in k)
z=s.iloc[b].reset_index(drop=True)
data=df.iloc[b][['sample_id','source_workbook','source_excel_row','doi_group','pce_bin','donor_key','acceptor_key']].reset_index(drop=True)
data['pair']=pd.factorize(pd.MultiIndex.from_frame(z))[0]
data['pce']=Y[b]
data['donor_id']=pd.factorize(z.Donor)[0]
data['acceptor_id']=pd.factorize(z.Acceptor)[0]
audit['largest_donor_n']=int(data.donor_id.value_counts().max())
audit['largest_acceptor_n']=int(data.acceptor_id.value_counts().max())
audit['largest_pair_n']=int(data.pair.value_counts().max())
audit['largest_paper_n']=int(data.doi_group.value_counts().max())
Path('checks.json').write_text(json.dumps(audit,indent=2))
def score(y,p):
    return dict(n=len(p),pearson_r=np.corrcoef(y,p)[0,1] if len(y)>1 and np.std(p)>0 else np.nan,mae_pce_pp=mean_absolute_error(y,p),rmse=np.sqrt(np.mean((y-p)**2)),r2=r2_score(y,p) if len(y)>1 else np.nan,bias=float(np.mean(p-y)))
def retrieve(tag,folder,epoch=None,mode='baseline',vscore=None):
    path=Path(folder)
    res=js(path/'scores.json')
    rec=pd.read_csv(path/'test.csv')
    assert rec.sample_id.equals(data.sample_id)
    assert rec.doi_group.equals(data.doi_group)
    assert rec.source_excel_row.equals(data.source_excel_row)
    assert rec.set.eq('test').all()
    np.testing.assert_allclose(rec.pce,data.pce,atol=1e-10,rtol=0)
    assert res.get('epoch')==epoch
    if epoch is not None:
        E=np.load(path/'embeddings.npz')
        A,B=E['train'],E['test']
        assert A.shape==(len(a),2*res['dim']) and B.shape==(len(b),2*res['dim'])
        np.testing.assert_array_equal(E['keep'],np.ptp(A,axis=0)>0)
        assert int(E['keep'].sum())==res['varying']
    assert res['features']==res['varying']+78
    p=rec.predicted.to_numpy()
    data[tag]=p
    output=score(Y[b],p)
    for m in ['n','pearson_r','mae_pce_pp','rmse','r2']:np.testing.assert_allclose(output[m],res[m],atol=1e-10,rtol=0)
    return dict(model=tag,folder=folder,rule=mode,epoch=epoch,dim=res['dim'],varying=res['varying'],features=res['features'],inner_r=vscore,**output)
def boot(names,by):
    p=data[names].to_numpy()
    y=data.pce.to_numpy()[:,None]
    g=pd.factorize(data[by])[0]
    N=g.max()+1
    values=np.column_stack([np.ones(len(y)),y,y*y,p,p*p,y*p,np.abs(p-y)])
    grouped=np.zeros((N,values.shape[1]))
    np.add.at(grouped,g,values)
    mult=np.random.default_rng(42).multinomial(N,np.ones(N)/N,size=5000)
    mu=mult@grouped
    mu=mu/mu[:,0:1]
    t,ty=mu[:,1:2],mu[:,2:3]
    xp,x2,xy,mae=np.split(mu[:,3:],4,axis=1)
    corr=(xy-xp*t)/np.sqrt(np.maximum(ty-t*t,1e-14)*np.maximum(x2-xp*xp,1e-14))
    result=[]
    for n in names:
        refs=['absolute']
        if n!='Morgan':refs+=['Morgan']
        if '2048' in n:refs+=[n.replace('2048','128')]
        for ref in refs:
            for m,values in [('pearson_r',corr),('mae_pce_pp',mae)]:
                delta=values[:,names.index(n)]-(0 if ref=='absolute' else values[:,names.index(ref)])
                lo,hi=np.quantile(delta,[.025,.975])
                value=score(Y[b],data[n].values)[m]-(0 if ref=='absolute' else score(Y[b],data[ref].values)[m])
                result.append(dict(by=by,clusters=N,model=n,ref=ref,metric=m,estimate=value,lo=lo,hi=hi))
    return pd.DataFrame(result)
def main():
    checks=[];scores=[retrieve('Morgan','Morgan')]
    for h in [128,2048]:
        q=js(f'{h}/selection.json')
        assert len(q['checks'])==5 and [m['epoch'] for m in q['checks']]==[8,16,24,32,40]
        best=max(q['checks'],key=lambda r:(r['pearson_r'],-r['mae_pce_pp'],-r['epoch']))
        assert q['best']==best
        e=best['epoch'];fix=str(h) if e==40 else 'fixed40_'+str(h)
        checks.extend([dict(dim=h,**v) for v in q['checks']])
        scores.extend([retrieve('fixed40_'+str(h),fix,40,'fixed40',q['checks'][-1]['pearson_r']),
                     retrieve('selected_'+str(h),str(h),e,'selected',best['pearson_r'])])
    names=[q['model'] for q in scores]
    table=pd.DataFrame(scores)
    assert len(names)==5
    data.to_csv('test_predictions.csv',encoding='utf-8-sig',index=False)
    table.to_csv('summary.csv',index=False)
    pd.DataFrame(checks).to_csv('inner_validation.csv',index=False)
    intervals=pd.concat([boot(names,k) for k in ['doi_group','pair','donor_id','acceptor_id']])
    intervals.to_csv('paired_intervals.csv',index=False)
    details=[]
    for col in ['source_workbook','pce_bin','donor_id','pair']:
        for label,g in data.groupby(col):
            for method in names:
                details.append(dict(by=col,group=label,model=method,**score(g.pce.to_numpy(),g[method].to_numpy())))
    pd.DataFrame(details).to_csv('subsets.csv',index=False)
    group_stats=[]
    for method in names:
        for unit in ['pair','doi_group','donor_id','acceptor_id']:
            dt=data.copy();dt['err']=np.abs(dt.pce-dt[method])
            avg=dt.groupby(unit)[['pce',method,'err']].mean()
            group_stats.append(dict(grouped_by=unit,model=method,n=len(avg),mae_group_equal=avg.err.mean(),r_means=avg.pce.corr(avg[method])))
    pd.DataFrame(group_stats).to_csv('groups.csv',index=False)
    print(table[['model','epoch','n','pearson_r','mae_pce_pp','rmse','r2','bias']].round(6).to_string(index=False))
    print(intervals.query('by=="doi_group" and model.str.contains("2048") and ref!="absolute"',engine='python')[['model','ref','metric','estimate','lo','hi']].round(6).to_string(index=False))
    print('SCORES CHECKED')
if __name__=='__main__':main()
