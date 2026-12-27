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
dims=[128,64,256,300,512,1024,2048]
torch.set_num_threads(3)
torch.set_float32_matmul_precision("high")
device=torch.device("cuda:0")
def emit(path,value):
    with path.with_suffix('.temp').open('w') as handle:json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False)
    path.with_suffix('.temp').replace(path)
for fn,_,expected in prep.SOURCES:
    assert hashlib.sha256((ROOT/'data'/fn).read_bytes()).hexdigest()==expected
data=np.load(ROOT/'inputs_and_split.npz')
a,b,y,strata=(data[k] for k in ['a','b','y','strata'])
fit_x,test_x=(data[k] for k in ['process_train','process_test'])
shared=pd.read_pickle(ROOT/'process_and_flags.pkl')
smiles=pd.read_csv(ROOT/'canonical_smiles.csv',keep_default_na=False).to_numpy()
assignment=pd.read_csv(ROOT/'split_assignments.csv')
assert np.array_equal(assignment.index[assignment.set=='train'],a)
assert np.array_equal(assignment.index[assignment.set=='test'],b)
assert len(a)==5841 and len(b)==1461 and len(y)==len(smiles)==len(shared)==7302
assert np.array_equal(np.sort(np.r_[a,b]),np.arange(7302))
assert prep.SEED==42 and cp.BATCH_SIZE==128 and cp.DEPTH==3
aa,bb=next(StratifiedShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(np.zeros(len(y)),strata))
assert np.array_equal(np.sort(aa),a) and np.array_equal(np.sort(bb),b)
inner,val=map(np.sort,train_test_split(a,test_size=.15,stratify=strata[a],random_state=prep.SEED+1))
assert set(np.r_[inner,val])==set(a) and len(inner)==4964 and len(val)==877
ix,vx=prep.fit_context(shared,inner,val)
for reference,check in zip([fit_x,test_x],prep.fit_context(shared,a,b)): np.testing.assert_array_equal(reference,check)
audit=json.loads((ROOT/'input_audit.json').read_text())
assert audit['extra_trees_for_both']==prep.extra_trees_params()
emit(HERE/'protocol.json',dict(dims=dims,device=torch.cuda.get_device_name(device),host=socket.gethostname(),chemprop=cp.chemprop_version,torch=torch.__version__,seed=prep.SEED,checkpoints=cp.CHECKPOINTS,inner_n=len(inner),validation_n=len(val),input_audit=audit,process_dimensions=fit_x.shape[1],pretrained=False))
print('Ready',torch.cuda.get_device_name(device),prep.extra_trees_params(),fit_x.shape,flush=True)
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
def one(h,workers,testjobs):
    dest=HERE/str(h);dest.mkdir(exist_ok=True)
    if (dest/'scores.json').exists():return
    cp.HIDDEN_SIZE=h
    torch.cuda.reset_peak_memory_stats(device)
    print('START',h,time.strftime('%X'),flush=True)
    if not (dest/'selection.json').exists():
        jobs=[]
        def checkpoint(model,e):
            learned=cp.structure_vectors(model,smiles[np.r_[inner,val]],device)
            jobs.append(workers.submit(validate,learned,e,dest))
        cp.train_encoder(smiles[inner],ix,y[inner],max(cp.CHECKPOINTS),device,phase=f'{h}_inner',checkpoint=checkpoint)
        checks=[job.result() for job in jobs]
        assert [s['epoch'] for s in checks]==list(cp.CHECKPOINTS)
        best=max(checks,key=lambda s:(s['pearson_r'],-s['mae_pce_pp'],-s['epoch']))
        emit(dest/'selection.json',dict(best=best,checks=checks))
    else:best=json.loads((dest/'selection.json').read_text())['best']
    e=best['epoch']
    print('LOCK',h,e,flush=True)
    gc.collect();torch.cuda.empty_cache()
    final=cp.train_encoder(smiles[a],fit_x,y[a],e,device,phase=f'{h}_final')
    learned=cp.structure_vectors(final,smiles[np.r_[a,b]],device)
    assert learned.shape==(len(y),2*h)
    with torch.inference_mode():
        ref=final.fingerprint([cp.molecular_batch(smiles[a[:16],k],device) for k in range(2)]).cpu().numpy()
    err=float(np.abs(learned[:16]-ref).max())
    emit(dest/'check.json',dict(peakGB=torch.cuda.max_memory_allocated(device)/1e9,params=sum(p.numel() for p in final.parameters()),max_error=err))
    torch.save({'state_dict':final.cpu().state_dict(),'compound_vector_dimensions':h,'depth':cp.DEPTH,'network_context_dimensions':fit_x.shape[1],'target_mean':float(y[a].mean()),'target_scale':float(y[a].std())},dest/'model_chemprop.pt')
    np.testing.assert_allclose(learned[:16],ref,rtol=2e-4,atol=2e-5)
    testjobs.append(workers.submit(test,learned,e,h,dest))
    print('GPU_DONE',h,time.strftime('%X'),flush=True)
if __name__=='__main__':
    failures=[]
    with ThreadPoolExecutor(max_workers=2) as workers:
        testjobs=[]
        for h in (list(map(int,sys.argv[1:])) or dims):
            try:one(h,workers,testjobs)
            except Exception:
                failures.append(h);traceback.print_exc()
            gc.collect();torch.cuda.empty_cache()
        for t in testjobs:t.result()
    assert not failures,failures
    print('FINISHED',flush=True)
