"""Recheck all saved estimators and verify identities and features."""
from pathlib import Path
import sys,joblib
import numpy as np,pandas as pd,json
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import prepare
import run_chemprop as cp
import torch
from evaluate import a,b,u,Y,s,df,ctx,fp,score,data

torch.set_num_threads(3);torch.set_float32_matmul_precision("high")
results=pd.read_csv('summary.csv')
pred=pd.read_csv('test_predictions.csv')
proc=pd.read_pickle('context.pkl')
names=pd.read_csv('name_index.csv',keep_default_na=False)
assert set(names.iloc[a].to_numpy().ravel()).isdisjoint(names.iloc[b].to_numpy().ravel())
assert pred.sample_id.equals(df.iloc[b].sample_id.reset_index(drop=True))
lookup={}
for t in a:
    for r in [0,1]:lookup.setdefault(fp[t,r].tobytes(),set()).add(s.iloc[t,r])
def formula(sm):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(sm))
same=[]
for r in b:
    is_hit=False
    for pos in [0,1]:
        match=lookup.get(fp[r,pos].tobytes(),set())
        if match:
            assert all(formula(s.iloc[r,pos])!=formula(old) for old in match)
            is_hit=True
    same.append(is_hit)
print('No name overlap, matches due to fingerprint collisions',sum(same),flush=True)
same=np.array(same)
report=[];supp=[]
for tag in results.model:
    for mask,kind in [(~same,'no_identical_fp'),(pred.donor_id!=pred.donor_id.value_counts().idxmax(),'exclude_most_frequent_donor'),(pred.pair!=pred.pair.value_counts().idxmax(),'exclude_most_frequent_pair')]:
        supp.append(dict(subset=kind,model=tag,**score(Y[b][mask],pred[tag].to_numpy()[mask])))
for f,records in results.groupby('folder'):
    folder=Path(f)
    reg=joblib.load(folder/'model_extra.joblib')
    idx=reg['embedding_columns_used']
    T=reg['context_transformer'].transform(proc.iloc[b])
    np.testing.assert_allclose(T,ctx['test'],rtol=0,atol=1e-10)
    err=0.
    if f=='Morgan':
        vectors=fp[b].reshape(len(b),-1)
        assert np.array_equal(idx,np.ptp(fp[a].reshape(len(a),-1),axis=0)>0)
    else:
        bundle=np.load(folder/'embeddings.npz')
        vectors=bundle['test']
        assert np.array_equal(bundle['keep'],idx)
        saved=torch.load(folder/'model_chemprop.pt',map_location='cpu',weights_only=True)
        assert saved['compound_vector_dimensions']==records.dim.iloc[0]
        cp.HIDDEN_SIZE=int(saved['compound_vector_dimensions'])
        assert saved['network_context_dimensions']==T.shape[1]
        model=cp.make_model(T.shape[1])
        model.load_state_dict(saved['state_dict'],strict=True)
        model=model.to('cuda:0').eval()
        encoded=cp.structure_vectors(model,s.iloc[b].to_numpy(),torch.device('cuda:0'))
        err=float(np.max(np.abs(vectors-encoded)))
        np.testing.assert_allclose(vectors,encoded,atol=4e-5,rtol=3e-4)
        del model,saved
        torch.cuda.empty_cache()
    combined=np.column_stack([T,vectors[:,idx]])
    p=reg['model'].predict(combined)
    for row in records.itertuples():
        maxdiff=np.max(np.abs(p-pred[row.model].values))
        assert maxdiff<1e-9
        report.append(dict(model=row.model,test_rows=len(b),vector_max_diff=err,pred_max_diff=maxdiff))
        print(row.model,len(b),err,maxdiff,flush=True)
pd.DataFrame(report).to_csv('reload_check.csv',index=False)
pd.DataFrame(supp).to_csv('sensitivity.csv',index=False)
print('RELOAD VERIFIED',flush=True)
