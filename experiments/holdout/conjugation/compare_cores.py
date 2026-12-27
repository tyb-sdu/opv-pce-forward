"""Compare whole-molecule and trimmed-side-chain fingerprint representations."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from hashlib import file_digest
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
HOLD = ROOT.parent
ROLE_DIR = HOLD / "roles"
sys.path.insert(0,str(ROLE_DIR))
import role_effects as roles

e = roles.e
MODEL_INPUTS = ("Donor","Acceptor")
LABEL = e.LABEL
CONFIGS = {}

def add(name,dx,ax,alpha=240.,exact=6.,core_id=0.,smooth=0.,full=0.,family="Ridge",**tree):
    CONFIGS[name] = {
        "donor": dx, "acceptor": ax, "alpha": alpha, "exact": exact, "core_id": core_id,
        "smooth": smooth, "full": full, "family": family, "params": tree,
    }

add("Reference_CDK_ridge","cdk8","cdk8")
for depth in (1,3):
    core=f"cut{depth}_CDK"
    add(f"Core{depth}_ridge",core,core)
    add(f"Core{depth}_ridge_smooth",core,core,smooth=2.)
    add(f"Core{depth}_with_exact_core",core,core,core_id=4.)
    add(f"Core{depth}_donor",core,"cdk8")
    add(f"Core{depth}_acceptor","cdk8",core)
    add(f"Core{depth}_and_full",core,core,full=1.)
    add(f"Core{depth}_full_smooth",core,core,full=1.,smooth=2.)
    add(f"Core{depth}_full_core_id",core,core,full=1.25,core_id=4.5,alpha=300.)
    add(f"Core{depth}_full_sidechain",core,core,full=1.,alpha=300.,side=.42)
    add(f"Morgan_core{depth}",f"cut{depth}_Morgan",f"cut{depth}_Morgan")
    add(f"LightGBM_core{depth}",core,core,family="LightGBM",num_leaves=31,n_estimators=330)
    add(f"LightGBM_core{depth}_full",core,core,family="LightGBM",full=1.,num_leaves=31,n_estimators=380)
    add(f"XGBoost_core{depth}_full",core,core,family="XGBoost",full=1.,n_estimators=330,colsample_bytree=.25)
for i,(alpha,smooth,exact) in enumerate([(150,2.5,6),(240,2,6),(360,3.5,6),(100,2.,3),(280,2.,9),(480,4.,10)]):
    add(f"Whole_CDK_smooth_{i}","cdk8","cdk8",alpha=alpha,smooth=smooth,exact=exact)
add("Whole_CDK_low_alpha","cdk8","cdk8",alpha=90.)
add("Whole_CDK_heavy_exact","cdk8","cdk8",alpha=260.,exact=12.)

def read_cdk(depth):
    path=ROOT/f"cdk_{depth}.tsv"
    bits=[]
    with path.open() as source:
        for i,line in enumerate(source):
            index,path7,path8,circular=line.rstrip("\n").split("\t")
            assert int(index)==i
            data=np.frombuffer(path8.encode(),dtype=np.uint8)-48
            bits.append(data)
    bits=np.stack(bits)
    assert bits.shape==(1297,1024) and np.isin(bits,[0,1]).all() and bits.any(axis=1).all()
    return bits

def prepare_data():
    pairs=[s.rstrip("\n").split("\t",1) for s in (HOLD/"cdk"/"molecule_index.tsv").open()]
    lookup={s:int(i) for i,s in pairs}
    samples={role:e.IDS[role].map(lookup).to_numpy(dtype=int) for role in MODEL_INPUTS}
    assert len(lookup)==1297
    for depth in (1,3):
        core=[line.rstrip("\n").split("\t",1) for line in (ROOT/f"cores_{depth}.tsv").open()]
        assert [int(i) for i,_ in core]==list(range(len(pairs)))
        core=np.array([s for _,s in core])
        bits={"CDK":read_cdk(depth),"Morgan":np.load(ROOT/f"morgan_{depth}.npy")}
        for method,block in bits.items():
            assert block.shape==(1297,1024) and block.any(axis=1).all()
            matrix=np.concatenate([block[samples[role]] for role in MODEL_INPUTS],axis=1)
            e.SET.views[f"cut{depth}_{method}"]=pd.DataFrame(matrix,columns=e.SET.views["cdk8"].columns)
        core_views[depth]=pd.DataFrame({role:core[samples[role]] for role in MODEL_INPUTS})
    print("Feature arrays prepared, matched rows",e.N,len(e.TEST),flush=True)

core_views = {}

def processed_basis(train,test,scale):
    a,b=roles.prepare_process(train,test)
    if not scale:
        return a,b
    added=[[],[]]
    num=e.base.PROCESS_NUMERIC+["Spin_first_rpm"]
    for field in num:
        x=train.process[field].to_numpy(dtype=float)
        z=test.process[field].to_numpy(dtype=float)
        observed=x[np.isfinite(x)]
        if not len(observed):
            continue
        knots=np.unique(np.quantile(observed,[.15,.35,.6,.85]))
        if len(knots)<3:
            continue
        center=np.median(observed)
        width=max(np.quantile(observed,.9)-np.quantile(observed,.1),np.std(observed)*.3,1e-6)
        xstd=np.clip((x-center)/width,-2.5,2.5)
        zstd=np.clip((z-center)/width,-2.5,2.5)
        for knot in (knots-center)/width:
            xa=np.maximum(xstd-knot,0)
            zb=np.maximum(zstd-knot,0)
            # The ordinary process block already carries missing-value flags.
            added[0].append(np.nan_to_num(xa,nan=0)*scale)
            added[1].append(np.nan_to_num(zb,nan=0)*scale)
    if not added[0]:
        return a,b
    return (sparse.hstack([a,np.column_stack(added[0])],format="csr"),
            sparse.hstack([b,np.column_stack(added[1])],format="csr"))

def blocks(train,test,role,view,cfg,ix,iy):
    first,second=[],[]
    for source,level in [(view,1.),("cdk8",cfg["full"])]:
        if not level:
            continue
        a=train.views[source].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        b=test.views[source].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        varying=a.max(axis=0)!=a.min(axis=0)
        a,b=a[:,varying],b[:,varying]
        norm=np.sqrt(np.square(a).sum(axis=1).mean())
        factor=10*level/(norm*np.sqrt(1+cfg["full"]**2))
        first.append(sparse.csr_matrix(a*factor))
        second.append(sparse.csr_matrix(b*factor))
    side=cfg["params"].get("side")
    if side:
        orig=train.views["cdk8"].filter(regex=f"^{role}_").to_numpy(dtype=np.uint8)
        hold=test.views["cdk8"].filter(regex=f"^{role}_").to_numpy(dtype=np.uint8)
        core=train.views[view].filter(regex=f"^{role}_").to_numpy(dtype=np.uint8)
        dst=test.views[view].filter(regex=f"^{role}_").to_numpy(dtype=np.uint8)
        a=(orig>core).astype(np.float32)
        b=(hold>dst).astype(np.float32)
        varying=a.max(axis=0)!=a.min(axis=0)
        a,b=a[:,varying],b[:,varying]
        norm=np.sqrt(np.square(a).sum(axis=1).mean())
        first.append(sparse.csr_matrix(a*(10*side/norm)))
        second.append(sparse.csr_matrix(b*(10*side/norm)))
    encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=True)
    first.append(encoder.fit_transform(train.identities[[role]])*cfg["exact"])
    second.append(encoder.transform(test.identities[[role]])*cfg["exact"])
    if cfg["core_id"]:
        depth=int(view[3])
        identities=core_views[depth]
        shallow=OneHotEncoder(handle_unknown="ignore",sparse_output=True)
        first.append(shallow.fit_transform(identities.iloc[ix][[role]])*cfg["core_id"])
        second.append(shallow.transform(identities.iloc[iy][[role]])*cfg["core_id"])
    return sparse.hstack(first,format="csr"),sparse.hstack(second,format="csr")

def predict(train,test,ix,iy,cfg):
    family=cfg["family"]
    if family=="Ridge":
        a,b=processed_basis(train,test,cfg["smooth"])
        role_data=[blocks(train,test,role,cfg[role.lower()],cfg,ix,iy) for role in MODEL_INPUTS]
        x=sparse.hstack([a,*[pair[0] for pair in role_data]],format="csr")
        z=sparse.hstack([b,*[pair[1] for pair in role_data]],format="csr")
        coef,intercept=roles.fit_coefficients(x,train.y,cfg["alpha"],train.doi,0.,None)
        return z@coef+intercept
    method=cfg["donor"]+("+cdk8" if cfg["full"] else "")
    x,z,_,_=e.matrices(train,test,family,{"view":method,"method":"direct","params":{}})
    params={**e.PREV["models"][family]["parameters"],**cfg["params"]}
    model=e.model_for(family,params)
    e.fit(model,family,x,train.y)
    return model.predict(z)

def work(job):
    name,fold=job
    path=ROOT/"predictions"/f"{name}.{fold}.npy"
    if path.is_file():
        return
    start=time.monotonic()
    if fold>=0:
        a,b=np.flatnonzero(e.BLOCK!=fold),np.flatnonzero(e.BLOCK==fold)
    else:
        a,b=np.arange(e.N),np.arange(e.N,e.N+len(e.TEST))
    train,test=e.SET.slice(a),e.SET.slice(b)
    assert set(train.doi).isdisjoint(test.doi)
    result=np.asarray(predict(train,test,a,b,CONFIGS[name]),dtype=float).reshape(-1)
    assert result.shape==(len(b),) and np.isfinite(result).all()
    with path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream,result)
    path.with_suffix(".tmp").replace(path)
    print("Fit",name,fold,round(time.monotonic()-start,1),flush=True)

def batch(jobs):
    with ProcessPoolExecutor(max_workers=int(os.environ.get("OPV_WORKERS",8))) as pool:
        pending={pool.submit(work,j):j for j in jobs}
        for job in as_completed(pending):
            try:
                job.result()
            except Exception as exc:
                raise RuntimeError(pending[job]) from exc

def out_of_fold(path, name):
    pred=np.empty(e.N)
    for i in range(3):
        pred[e.BLOCK==i]=np.load(path/f"{name}.{i}.npy")
    return pred

def compare_validate():
    jobs=[(name,fold) for name in CONFIGS for fold in range(3)]
    np.random.default_rng(42).shuffle(jobs)
    print("Training combinations",len(CONFIGS),"fits",len(jobs),flush=True)
    batch(jobs)
    y=e.SET.y[:e.N]
    predictions={name:out_of_fold(ROOT/"predictions",name) for name in CONFIGS}
    records=[]
    for name,pred in predictions.items():
        rs=[pearsonr(y[e.BLOCK==i],pred[e.BLOCK==i]).statistic for i in range(3)]
        records.append({"model":name,"mean_r":np.mean(rs),"family":CONFIGS[name]["family"],
                        **{f"r{i}":r for i,r in enumerate(rs)}})
    table=pd.DataFrame(records).sort_values("mean_r",ascending=False)
    table.to_csv(ROOT/"validation_scores.csv",index=False)
    best=table.model.iloc[0]
    # Keep representatives from each method so that the held-out comparison is informative.
    candidates=list(dict.fromkeys([best,*table.groupby("family",sort=False).head(3).model,
                                  *table[table.model.str.contains("Core[13]")].head(3).model,
                                  "Reference_CDK_ridge"]))
    matrix=np.column_stack([predictions[name] for name in candidates])
    weight=e.learn_weights(matrix,y,.006)
    plan={"main":best,"test_models":candidates,"blend_weights":dict(zip(candidates,map(float,weight))),
          "split_sha256":e.digest(HOLD/"split_assignments.csv"),
          "source_sha256":e.digest(e.old.SOURCE),"configurations":CONFIGS}
    (ROOT/"selection.json").write_text(json.dumps(plan,indent=2))
    print(table.head(12).round(6).to_string(index=False),flush=True)
    print("CHOICES LOCKED",best,flush=True)

def compare_test():
    plan=json.loads((ROOT/"selection.json").read_text())
    assert plan["split_sha256"]==e.digest(HOLD/"split_assignments.csv")
    assert plan["source_sha256"]==e.digest(e.old.SOURCE)
    names=plan["test_models"]
    batch([(n,-1) for n in names])
    saved=pd.read_csv(ROLE_DIR/"test_predictions.csv",encoding="utf-8-sig")
    assert saved.sample_id.equals(e.TEST.sample_id) and saved.doi_group.equals(e.TEST.doi_group)
    assert set(e.TRAIN.doi_group).isdisjoint(e.TEST.doi_group)
    y=e.TEST[LABEL].to_numpy()
    np.testing.assert_allclose(saved[LABEL],y,rtol=0,atol=1e-12)
    p={n:np.load(ROOT/"predictions"/f"{n}.-1.npy") for n in names}
    np.testing.assert_allclose(p["Reference_CDK_ridge"],saved.cdk_additive,rtol=0,atol=1e-10)
    p["Training_selected_ensemble"]=sum(p[name]*w for name,w in plan["blend_weights"].items())
    p["Fixed_average_with_reference"]=.5*(p["Training_selected_ensemble"]+p["Reference_CDK_ridge"])
    table=pd.DataFrame([{"model":n,**roles.score(y,v)} for n,v in p.items()])
    table.sort_values("pearson_r",ascending=False).to_csv(ROOT/"test_scores.csv",index=False)
    e.TEST[e.old.KEYS+[LABEL]].assign(**p).to_csv(ROOT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    print(table.sort_values("pearson_r",ascending=False).round(6).to_string(index=False),flush=True)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    (ROOT/"predictions").mkdir(exist_ok=True)
    prepare_data()
    if sys.argv[1]=="validation":
        compare_validate()
    elif sys.argv[1]=="test":
        compare_test()
