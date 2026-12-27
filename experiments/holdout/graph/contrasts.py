"""Fit processing effects using paired observations from the same material system and article."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator,lsqr
from scipy.stats import pearsonr
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score

ROOT=Path(__file__).resolve().parent
HOLD=ROOT.parent
sys.path.insert(0,str(HOLD/"roles"))
import role_effects as roles

e=roles.e
OUT=ROOT/"process_contrasts"
MODELS={}
for interaction in (0, 12):
    for strength in (0., 1., 3., 8.):
        for penalty in (160., 280.):
            name=f"rank{interaction}_weight{int(strength)}_alpha{int(penalty)}"
            MODELS[name] = (interaction,strength,penalty)

def quality_basis(train,test,width):
    x,z=roles.prepare_process(train,test)
    if not width:
        return x,z
    a,b=x.toarray(),z.toarray()
    numeric_cols=e.base.PROCESS_NUMERIC+["Spin_first_rpm"]
    process_a=train.process[numeric_cols].to_numpy(dtype=float)
    process_b=test.process[numeric_cols].to_numpy(dtype=float)
    median=np.nanmedian(process_a,axis=0)
    deviation=np.maximum(np.nanstd(process_a,axis=0),1e-4)
    pa=np.clip(np.nan_to_num((process_a-median)/deviation),-3,3)
    pb=np.clip(np.nan_to_num((process_b-median)/deviation),-3,3)
    train_vars=[a]
    test_vars=[b]
    for role in ("Donor","Acceptor"):
        u=train.views["cdk8"].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        v=test.views["cdk8"].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        svd=TruncatedSVD(n_components=width,random_state=42,n_iter=5)
        ua=svd.fit_transform(u)
        ub=svd.transform(v)
        norm=StandardScaler().fit(ua)
        ua=np.clip(norm.transform(ua),-4,4)
        ub=np.clip(norm.transform(ub),-4,4)
        train_vars.append(np.einsum("ni,nj->nij",ua,pa).reshape(len(ua),-1)*.65)
        test_vars.append(np.einsum("ni,nj->nij",ub,pb).reshape(len(ub),-1)*.65)
    return sparse.csr_matrix(np.column_stack(train_vars)),sparse.csr_matrix(np.column_stack(test_vars))

def difference_solver(full, z, target, doi_pair, strength, alpha):
    codes = pd.factorize(doi_pair)[0]
    counts=np.bincount(codes)
    eligible=counts[codes]>1
    n=len(target)
    def center(local):
        return (local-(np.bincount(codes,weights=local)/counts)[codes])*eligible
    weight=np.sqrt(strength)
    def apply(v):
        return np.r_[v-v.mean(),weight*center(v)]
    def apply_transpose(v):
        a,b=v[:n],v[n:]
        return a-a.mean()+weight*center(b)
    operator=LinearOperator((2*n,full.shape[1]),matvec=lambda v:apply(full@v),
                             rmatvec=lambda v:full.T@apply_transpose(v),dtype=np.float64)
    fit=lsqr(operator,apply(target),damp=np.sqrt(alpha),atol=1e-6,btol=1e-6,iter_lim=450)
    assert fit[1] in (1,2,4,5),fit[1]
    return z@fit[0]+np.mean(target-full@fit[0])

def fit_slice(block):
    if block<0:
        i,j=np.arange(e.N),np.arange(e.N,e.N+len(e.TEST))
    else:
        i,j=np.flatnonzero(e.BLOCK!=block),np.flatnonzero(e.BLOCK==block)
    train,test=e.SET.slice(i),e.SET.slice(j)
    assert set(train.doi).isdisjoint(test.doi)
    pair=e.process_groups(train,False).Pair
    doi_pair=train.doi+"\x1f"+pair
    print("Matched rows",block, int(doi_pair.duplicated(keep=False).sum()), flush=True)
    spec=roles.PREDICTORS["cdk_additive"]
    bits=[roles.input_block(train,test,label,spec) for label in ("Donor","Acceptor")]
    matrices={}
    for width in (0,12):
        a,b=quality_basis(train,test,width)
        matrices[width]=(
            sparse.hstack([a,*[m[0] for m in bits]],format="csr"),
            sparse.hstack([b,*[m[1] for m in bits]],format="csr"))
    pred={}
    for name,(width,strength,alpha) in MODELS.items():
        x,z=matrices[width]
        p=difference_solver(x,z,train.y,doi_pair,strength,alpha)
        if (width,strength,alpha)==(0,0.,160.):
            co,ic=roles.fit_coefficients(x,train.y,alpha,train.doi,0.,None)
            np.testing.assert_allclose(z@co+ic,p,atol=5e-4,rtol=0)
        assert np.isfinite(p).all() and p.shape==(len(j),)
        pred[name]=p
    np.savez(OUT/f"fold_{block}.npz",**pred)
    print("Finished",block,flush=True)

def plan():
    rows=[]
    y=e.SET.y[:e.N]
    for name,params in MODELS.items():
        r=[]
        for b in range(3):
            with np.load(OUT/f"fold_{b}.npz") as stored:
                r.append(pearsonr(y[e.BLOCK==b],stored[name]).statistic)
        rows.append({"model":name,"r_mean":np.mean(r),**{f"r{i}":item for i,item in enumerate(r)}})
    rank=pd.DataFrame(rows).sort_values("r_mean",ascending=False)
    rank.to_csv(OUT/"validation.csv",index=False)
    choice={"selected":rank.model.iloc[0],"averaged":rank.model.head(3).tolist(),
            "spec":MODELS,"split":e.digest(HOLD/"split_assignments.csv")}
    (OUT/"selection.json").write_text(json.dumps(choice,indent=2))
    print(rank.round(5).to_string(index=False),flush=True)
    print("LOCKED",flush=True)

def report():
    choice=json.loads((OUT/"selection.json").read_text())
    assert choice["split"]==e.digest(HOLD/"split_assignments.csv")
    scores=np.load(OUT/"fold_-1.npz")
    p={name:scores[name] for name in MODELS}
    reference=pd.read_csv(HOLD/"roles"/"test_predictions.csv",encoding="utf-8-sig")
    assert e.TEST.sample_id.equals(reference.sample_id) and e.TEST.doi_group.equals(reference.doi_group)
    y=e.TEST[e.LABEL].to_numpy()
    np.testing.assert_allclose(y,reference[e.LABEL],rtol=0,atol=1e-12)
    p["Train_selected_average"]=np.mean([p[n] for n in choice["averaged"]],axis=0)
    p["Role_CDK_reference"]=reference.cdk_additive.to_numpy()
    p["Contrast_and_CDK_equal_blend"]=(p["Role_CDK_reference"]+p["Train_selected_average"])/2
    records=[]
    for name,values in p.items():
        records.append(dict(model=name,n=len(y),pearson_r=pearsonr(y,values).statistic,
                            mae=mean_absolute_error(y,values),rmse=root_mean_squared_error(y,values),
                            r_squared=r2_score(y,values)))
    results=pd.DataFrame(records).sort_values("pearson_r",ascending=False)
    results.to_csv(OUT/"test_scores.csv",index=False)
    e.TEST[e.old.KEYS+[e.LABEL]].assign(**p).to_csv(OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    print(results.round(6).to_string(index=False),flush=True)
    print("CONTRASTS COMPLETE",flush=True)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(fit_slice,i) for i in range(3)]
        for job in as_completed(jobs):
            job.result()
    plan()
    fit_slice(-1)
    report()
