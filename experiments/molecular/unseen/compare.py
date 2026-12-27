"""Chemprop dimension comparison. Use the original functions and weights initialized from scratch."""
from pathlib import Path
import os,sys,json,time,hashlib,traceback,socket,gc
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import run_chemprop as cp
import prepare as prep
import numpy as np
import pandas as pd
import torch,joblib
from sklearn.model_selection import train_test_split,StratifiedShuffleSplit
from sklearn.metrics import r2_score
dims=[128,2048]
torch.set_num_threads(3)
torch.set_float32_matmul_precision("high")
device=torch.device("cuda:0")
def emit(path,value):
    with path.with_suffix('.temp').open('w') as handle:json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False)
    path.with_suffix('.temp').replace(path)
for fn,_,expected in prep.SOURCES:
    assert hashlib.sha256((ROOT/'data'/fn).read_bytes()).hexdigest()==expected
split=np.load('locked.npz')
a,b,u=split['a'],split['b'],split['u']
y,strata=(np.load('labels.npz')[c] for c in ('y','strata'))
assignment=pd.read_csv('assignment.csv')
smiles=pd.read_csv('canonical.csv',keep_default_na=False).to_numpy()
shared=pd.read_pickle('context.pkl')
assert np.array_equal(assignment.index[assignment.set=='train'],a)
assert np.array_equal(assignment.index[assignment.set=='test'],b)
assert np.array_equal(np.sort(np.r_[a,b,u]),np.arange(7302))
assert len(b)==int(np.ceil((len(a)+len(b))*.20))
assert set(smiles[a].ravel()).isdisjoint(smiles[b].ravel())
assert set(assignment.iloc[a].doi_group).isdisjoint(assignment.iloc[b].doi_group)
assert set(assignment[['donor_key','acceptor_key']].iloc[a].to_numpy().ravel()).isdisjoint(assignment[['donor_key','acceptor_key']].iloc[b].to_numpy().ravel())
assert prep.SEED==42 and cp.BATCH_SIZE==128 and cp.DEPTH==3
inner,val=map(np.sort,train_test_split(a,test_size=.15,stratify=strata[a],random_state=prep.SEED+1))
assert set(np.r_[inner,val])==set(a) and not set(val)&set(b)
ix,vx=prep.fit_context(shared,inner,val)
fit_x,test_x=prep.fit_context(shared,a,b)
np.savez_compressed('context_arrays.npz',train=fit_x,test=test_x,inner=inner,val=val)
audit=json.loads((ROOT/'input_audit.json').read_text())
assert audit['extra_trees_for_both']==prep.extra_trees_params()
cfg=dict(dims=dims,device=torch.cuda.get_device_name(device),host=socket.gethostname(),chemprop=cp.chemprop_version,torch=torch.__version__,seed=prep.SEED,checkpoints=cp.CHECKPOINTS,inner_n=len(inner),validation_n=len(val),process_dimensions=fit_x.shape[1],pretrained=False,split=hashlib.sha256(Path('assignment.csv').read_bytes()).hexdigest(),extra_trees=prep.extra_trees_params(),features=audit['process_columns']+audit['polymer_columns'],sources=audit['sources'])
emit(HERE/'protocol.json',cfg)
print('Ready',torch.cuda.get_device_name(device),prep.extra_trees_params(),fit_x.shape,test_x.shape,flush=True)
def metrics(truth,p):
    return {**prep.scores(truth,p),'rmse':float(np.sqrt(np.mean((truth-p)**2))),'r2':float(r2_score(truth,p))}
def validate(learned,e,dest):
    p,reg,keep=cp.fit_extra(ix,learned[:len(inner)],y[inner],vx,learned[len(inner):])
    v={'epoch':e,**metrics(y[val],p),'varying':int(keep.sum())}
    emit(dest/f'val_{e}.json',v)
    print('Validation',dest.name,e,round(v['pearson_r'],6),flush=True)
    return v
def test(learned,e,h,dest):
    p,reg,keep=cp.fit_extra(fit_x,learned[:len(a)],y[a],test_x,learned[len(a):])
    sample=assignment.iloc[b].reset_index(drop=True).copy()
    assert sample.set.eq('test').all()
    sample['pce']=y[b]
    sample['predicted']=p
    sample.to_csv(dest/'test.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(dest/'embeddings.npz',train=learned[:len(a)],test=learned[len(a):],train_id=assignment.sample_id.values[a],test_id=sample.sample_id.values,keep=keep)
    joblib.dump({'model':reg,'context_transformer':__import__('strict_models').preprocess(shared.columns).fit(shared.iloc[a]),'embedding_columns_used':keep},dest/'model_extra.joblib',compress=3)
    result=dict(dim=h,epoch=e,joined=2*h,varying=int(keep.sum()),donor_used=int(keep[:h].sum()),acceptor_used=int(keep[h:].sum()),features=int(reg.n_features_in_),**metrics(y[b],p))
    assert result['features']==int(keep.sum())+fit_x.shape[1]
    emit(dest/'scores.json',result)
    print('TEST',json.dumps(result),flush=True)
