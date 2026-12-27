"""One split only. Select solely by retained record count, fixed PCE bins and 80/20 ratio. No model output."""
from pathlib import Path
import os,sys,json,time,hashlib
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.optimize import Bounds,LinearConstraint,milp
from rdkit import Chem
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from prepare import SOURCES,KEYS,SEED,BOUNDS
for f,_,expected in SOURCES:assert hashlib.sha256((ROOT/'data'/f).read_bytes()).hexdigest()==expected
s=pd.read_csv(ROOT/'split_assignments.csv')
z=pd.read_csv(ROOT/'canonical_smiles.csv',keep_default_na=False)
d=np.load(ROOT/'inputs_and_split.npz')
y,strata=d['y'],d['strata']
assert len(s)==len(z)==len(y)==7302 and s.sample_id.is_unique
assert np.array_equal(strata,pd.cut(y,BOUNDS,right=False).codes)
# Keep original SMILES for encoding. During splitting, also group stereochemical variants by connectivity.
def ident(sm):
    m=Chem.MolFromSmiles(sm)
    assert m is not None and m.GetNumAtoms()
    return Chem.MolToSmiles(m,isomericSmiles=False,canonical=True)
lookup={sm:ident(sm) for sm in sorted(set(z.values.ravel()))}
iso=z.apply(lambda c:c.map(lookup))
values=sorted(set(iso.values.ravel()))
idx={v:k for k,v in enumerate(values)}
mol=iso.apply(lambda c:c.map(idx))
pidx,papers=pd.factorize(s.doi_group,sort=True)
# Binary molecule labels; use a test block only when both structures are held.
# A training record is retained iff both molecules are training molecules and the DOI has no test row.
pn=len(values)
edges=pd.MultiIndex.from_frame(mol)
code,pairs=pd.factorize(edges,sort=True)
N=len(pairs)
joint,jp=pd.factorize(pd.MultiIndex.from_arrays([code,pidx]),sort=True)
J=len(jp)
pid=pn+N;rid=pid+len(papers)
slack=rid+J
nb=10
nvar=slack+nb
cost=np.zeros(nvar)
integer=np.zeros(nvar)
integer[:pn]=1
lower=np.zeros(nvar)
upper=np.ones(nvar)
upper[slack:]=np.inf
ii=[];jj=[];vv=[];lo=[];hi=[]
def row(expr,low=-np.inf,high=np.inf):
    ii.extend([len(lo)]*len(expr))
    for j,c in expr:jj.append(j);vv.append(c)
    lo.append(low);hi.append(high)
for j,(a,b) in enumerate(pairs.tolist()):
    ts=pn+j
    row([(ts,1),(a,-1)],high=0);row([(ts,1),(b,-1)],high=0)
    row([(ts,1),(a,-1),(b,-1)],low=-1)
for paper in range(len(papers)):
    linked=np.unique(code[pidx==paper])
    for k in linked:row([(pid+paper,1),(pn+k,-1)],low=0)
    row([(pid+paper,1)]+[(pn+k,-1) for k in linked],high=0)
for j,(k,p) in enumerate(jp.tolist()):
    a,b=pairs[k]
    tr=rid+j
    for element in [a,b,pid+p]:row([(tr,1),(element,1)],high=1)
    row([(tr,1),(a,1),(b,1),(pid+p,1)],low=1)
nr=np.bincount(joint); nt=np.bincount(code)
# 80/20 among admissible rows, 20% rounded up, at least 1100 held-out.
row([(pn+q,4*n) for q,n in enumerate(nt)]+[(rid+q,-n) for q,n in enumerate(nr)],low=0,high=4)
row([(pn+q,n) for q,n in enumerate(nt)],low=1100,high=1461)
# Reward retained data and penalize deviations from original ten stratum fractions.
cost[pn:pn+N]=-nt;cost[rid:rid+J]=-nr
cost[slack:]=4.0
for k in range(nb):
    fraction=(strata==k).mean()
    dev=np.bincount(code[strata==k],minlength=N)-fraction*nt
    expr=[(pn+q,w) for q,w in enumerate(dev)]
    row(expr+[(slack+k,-1)],high=0)
    row(expr+[(slack+k,1)],low=0)
    row([(pn+q,w) for q,w in enumerate(np.bincount(code[strata==k],minlength=N)) if w],low=20)
A=coo_matrix((vv,(ii,jj)),shape=(len(lo),nvar)).tocsr()
print('PROBLEM',nvar,len(lo),pn,N,J,flush=True)
result=milp(cost,integrality=integer,bounds=Bounds(lower,upper),constraints=LinearConstraint(A,lo,hi),
            options={'disp':True,'time_limit':115.,'mip_rel_gap':.006,'presolve':True})
assert result.x is not None,result.message
held=np.where(result.x[:pn]>.5)[0]
test=mol.isin(held).all(axis=1).to_numpy()
train=(~mol.isin(held).any(axis=1)&~s.doi_group.isin(s.doi_group[test])).to_numpy()
omit=~(train|test)
a,b,u=[np.flatnonzero(v) for v in [train,test,omit]]
assert not set(iso.iloc[a].values.ravel()) & set(iso.iloc[b].values.ravel())
assert not set(z.iloc[a].values.ravel()) & set(z.iloc[b].values.ravel())
assert not set(s.doi_group.iloc[a]) & set(s.doi_group.iloc[b])
assert 0<=4*len(b)-len(a)<=4
assert np.array_equal(np.sort(np.r_[a,b,u]),np.arange(7302))
assert np.array_equal(test,np.round(result.x[pn:pn+N])[code]) and np.array_equal(train,np.round(result.x[rid:rid+J])[joint])
summ={}
for name,ind in [('train',a),('test',b),('excluded',u)]:
    summ[name]=dict(n=len(ind),D=z.iloc[ind].Donor.nunique(),A=z.iloc[ind].Acceptor.nunique(),pairs=len(z.iloc[ind].drop_duplicates()),papers=s.iloc[ind].doi_group.nunique(),bins=np.bincount(strata[ind],minlength=10).tolist(),sources=s.iloc[ind].source_workbook.value_counts().to_dict(),mean=float(y[ind].mean()),std=float(y[ind].std()))
summ['gap']=float(result.mip_gap)
summ['overlap']={'structure':0,'ignoring_stereo':0,'doi':0}
summ['n_old_test_without_any_seen_molecule']=int((~z.iloc[d['b']].isin(set(z.iloc[d['a']].values.ravel())).any(axis=1)).sum())
summ['retained_fraction']=float((len(a)+len(b))/len(s))
summ['drop_mixed']=int((mol.isin(held).sum(axis=1)==1).sum())
summ['drop_doi']=len(u)-summ['drop_mixed']
print(json.dumps(summ,ensure_ascii=False),flush=True)
assert not Path('locked.npz').exists()
s['previous_set']=s['set']
s['set']=np.where(train,'train',np.where(test,'test','excluded'))
s['donor_key']=mol.Donor;s['acceptor_key']=mol.Acceptor
s['excluded_reason']=np.where(omit,np.where(mol.isin(held).sum(axis=1)==1,'mixed_pair','test_publication'),'')
s.to_csv('assignment.csv',encoding='utf-8-sig',index=False)
Path('split.json').write_text(json.dumps(summ,ensure_ascii=False,indent=2))
np.savez_compressed('locked.npz',a=a,b=b,u=u)
