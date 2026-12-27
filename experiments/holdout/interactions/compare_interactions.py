"""Predict PCE from interactions and training-only paper effects."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator,lsqr
from scipy.stats import pearsonr
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score

OUT=Path(__file__).resolve().parent
HOLD=OUT.parent
PREVIOUS=HOLD/"multiview"
sys.path.insert(0,str(PREVIOUS))
import extended as previous
e=previous.e
base=e.base
LABEL=e.LABEL

OLD_RIDGE=e.CONFIGS["poly_ridge_350"]
ID_RIDGE=e.CONFIGS["exactRidge_morgan_cdk8_450"]
OLD_BLEND=json.loads((PREVIOUS/"selection.json").read_text())["global"]
CONFIGS={}

def define(name,kind,**kwargs):
    CONFIGS[name]={"kind":kind,**kwargs}

define("process_interactions_unchanged","prior_ridge",ridge="poly")
for view in ("morgan","cdk8","morgan+cdk8"):
    for rank,penalty in ((16,350),(32,850)):
        define(f"bilinear_{view.replace('+','_')}_{rank}","ridge",view=view,rank=rank,alpha=penalty,
               shrink=0,interaction_scale=.65,context=False)
for strength in (8,25,75,220):
    define(f"DOI_ridge_{strength}","ridge",view="",rank=0,alpha=350,shrink=strength,
           interaction_scale=0,context=False)
for strength,rank,scale in ((8,16,.45),(25,24,.6),(75,24,.45),(25,36,.6),(100,40,.4)):
    define(f"DOI_bilinear_{strength}_{rank}","ridge",view="morgan+cdk8",rank=rank,alpha=550,
           shrink=strength,interaction_scale=scale,context=True)
for family,views in (("LightGBM",("morgan+cdk8","count3")),("XGBoost",("morgan","morgan+cdk8"))):
    for j,view in enumerate(views):
        for strength in (12,40):
            define(f"DOI_{family}_{j}_{strength}","tree",family=family,view=view,shrink=strength)
define("bilinear_ridge_no_exact_ID","ridge",view="morgan+cdk8",rank=24,alpha=350,
       shrink=0,interaction_scale=.6,context=True,no_id=True)

def components(train,test,views,rank):
    output=[]
    for role in ("Donor","Acceptor"):
        ca=[]
        cb=[]
        for view in views.split("+"):
            first=train.views[view].filter(regex="^"+role+"_").to_numpy(dtype=np.float32)
            second=test.views[view].filter(regex="^"+role+"_").to_numpy(dtype=np.float32)
            magnitude=np.sqrt(np.square(first).sum(axis=1).mean())
            ca.append(first/magnitude)
            cb.append(second/magnitude)
        a=np.hstack(ca)
        b=np.hstack(cb)
        proj=TruncatedSVD(n_components=rank,n_iter=6,random_state=42)
        z=proj.fit_transform(a)
        t=proj.transform(b)
        scale=StandardScaler().fit(z)
        output.append((np.clip(scale.transform(z),-5,5),np.clip(scale.transform(t),-5,5)))
    return output

def process_basis(train,test):
    numerics=base.PROCESS_NUMERIC+["Spin_first_rpm"]
    a=train.process[numerics].to_numpy(dtype=float)
    b=test.process[numerics].to_numpy(dtype=float)
    center=np.nanmedian(a,axis=0)
    spread=np.nanpercentile(a,75,axis=0)-np.nanpercentile(a,25,axis=0)
    spread=np.maximum(spread,np.maximum(1e-5,.45*np.nanstd(a,axis=0)))
    clean=lambda x: np.clip(np.nan_to_num((x-center)/spread,nan=0),-4,4)
    return clean(a),clean(b)

def design(train,test,c):
    if c.get("no_id"):
        x,z=e.encode(e.fingerprint_frame(train,"morgan+cdk8"),
                     e.fingerprint_frame(test,"morgan+cdk8"),"ElasticNet")
    else:
        x,z,_,_=e.matrices(train,test,"RidgeID",OLD_RIDGE)
    if c["rank"]:
        (da,db),(aa,ab)=components(train,test,c["view"],c["rank"])
        cross_a=np.einsum("ni,nj->nij",da,aa,optimize=True).reshape(len(da),-1)
        cross_b=np.einsum("ni,nj->nij",db,ab,optimize=True).reshape(len(db),-1)
        scale=c["interaction_scale"]
        feature_train=[scale*cross_a]
        feature_test=[scale*cross_b]
        if c["context"]:
            pa,pb=process_basis(train,test)
            # Material projections interact only with the measured process variables in each device.
            for a,b in ((da,db),(aa,ab)):
                feature_train.append(.34*np.einsum("ni,nj->nij",a,pa,optimize=True).reshape(len(a),-1))
                feature_test.append(.34*np.einsum("ni,nj->nij",b,pb,optimize=True).reshape(len(b),-1))
        x=sparse.hstack([sparse.csr_matrix(x),sparse.csr_matrix(np.column_stack(feature_train))],format="csr")
        z=sparse.hstack([sparse.csr_matrix(z),sparse.csr_matrix(np.column_stack(feature_test))],format="csr")
    return sparse.csr_matrix(x),sparse.csr_matrix(z)

def grouped_ridge(x,y,z,groups,alpha,shrink):
    idx,_=pd.factorize(groups)
    sizes=np.bincount(idx)
    factor=(1-np.sqrt(shrink/(sizes+shrink)))/sizes if shrink else np.zeros_like(sizes,dtype=float)
    def apply(v):
        return v - (np.bincount(idx,weights=v)*factor)[idx]
    unit=apply(np.ones(len(y)))
    uu=unit@unit
    def center(v):
        return v-unit*(unit@v)/uu
    def matvec(v):
        return center(apply(x@v))
    def rmatvec(v):
        return x.T@apply(center(v))
    operator=LinearOperator(x.shape,matvec=matvec,rmatvec=rmatvec,dtype=np.float64)
    result=lsqr(operator,center(apply(y)),damp=np.sqrt(alpha),atol=1e-6,btol=1e-6,iter_lim=600)
    assert result[1] in (1,2,4,5),result[1]
    beta=result[0]
    intercept=(unit@apply(y-x@beta))/uu
    return z@beta+intercept

def corrected_tree(train,test,c):
    family=c["family"]
    params=e.PREV["models"][family]["parameters"].copy()
    x,z,_,_=e.matrices(train,test,family,{"view":c["view"],"method":"direct","params":{}})
    group,_=pd.factorize(train.doi)
    size=np.bincount(group)
    y=train.y
    adjusted=y.copy()
    for iteration in range(3):
        reg=e.model_for(family,params)
        e.fit(reg,family,x,adjusted)
        residual=y-reg.predict(x)
        shift=np.bincount(group,weights=residual)/(size+c["shrink"])
        shift-=np.average(shift,weights=size)
        adjusted=y-shift[group]
    return np.asarray(reg.predict(z),dtype=float).reshape(-1)

def fit_one(job):
    name,block=job
    started=time.monotonic()
    cfg=CONFIGS[name]
    if block>=0:
        a=np.flatnonzero(e.BLOCK!=block)
        b=np.flatnonzero(e.BLOCK==block)
        dest=OUT/"folds"/f"{name}.{block}.npy"
    else:
        a=np.arange(e.N)
        b=np.arange(e.N,e.N+len(e.TEST))
        dest=OUT/"fitted_test"/f"{name}.npy"
    if dest.exists():
        return
    train,test=e.SET.slice(a),e.SET.slice(b)
    assert set(train.doi).isdisjoint(test.doi)
    y=train.y
    if cfg["kind"]=="ridge":
        x,z=design(train,test,cfg)
        p=grouped_ridge(x,y,z,train.doi,cfg["alpha"],cfg["shrink"])
    elif cfg["kind"]=="tree":
        p=corrected_tree(train,test,cfg)
    else:
        p=e.predict(train,test,OLD_RIDGE if cfg["ridge"]=="poly" else ID_RIDGE)
    p=np.asarray(p,dtype=float)
    assert p.shape==(len(b),) and np.isfinite(p).all()
    tmp=dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.save(f,p)
    tmp.replace(dest)
    print("finished",name,block,round(time.monotonic()-started,1),flush=True)

def batch(jobs):
    with ProcessPoolExecutor(max_workers=9) as pool:
        tasks={pool.submit(fit_one,job):job for job in jobs}
        for f in as_completed(tasks):
            try:
                f.result()
            except Exception as exc:
                raise RuntimeError(tasks[f]) from exc

def vector(directory,name):
    y=np.zeros(e.N)
    for i in range(3):
        y[e.BLOCK==i]=np.load(directory/f"{name}.{i}.npy")
    return y

def group_validate():
    (OUT/"folds").mkdir(exist_ok=True)
    jobs=[(n,b) for n in CONFIGS for b in range(3)]
    np.random.default_rng(20261219).shuffle(jobs)
    print("validation jobs",len(jobs),flush=True)
    batch(jobs)
    y=e.SET.y[:e.N]
    results={}
    scores=[]
    for name,cfg in CONFIGS.items():
        p=vector(OUT/"folds",name)
        inside=[pearsonr(y[e.BLOCK==j],p[e.BLOCK==j]).statistic for j in range(3)]
        results[name]=p
        scores.append(dict(model=name,kind=cfg["kind"],mean_validation_r=np.mean(inside),
                           **{f"block{j}":r for j,r in enumerate(inside)}))
    assert np.allclose(results["process_interactions_unchanged"],vector(PREVIOUS/"folds","poly_ridge_350"))
    ranking=pd.DataFrame(scores).sort_values("mean_validation_r",ascending=False)
    ranking.to_csv(OUT/"validation_scores.csv",index=False)
    print(ranking.to_string(index=False),flush=True)
    selected=ranking.groupby("kind",sort=False).head(3).model.tolist()
    selected=[name for name in selected if CONFIGS[name]["kind"]!="prior_ridge"]
    reference=sum(w*vector(PREVIOUS/"folds",name) for name,w in OLD_BLEND.items() if w>0)
    # Use the existing training-only blend as a fixed anchor before assessing the test data.
    matrix=np.column_stack([reference]+[results[name] for name in selected])
    weights=e.learn_weights(matrix,y,.007)
    plan=dict(selected=selected,weights=dict(zip(["Previous_training_blend",*selected],map(float,weights))),
              configurations=CONFIGS,main_single=selected[0],
              legacy_anchor="Global_blend",prior_results=e.digest(PREVIOUS/"selection.json"),
              split_hash=e.digest(HOLD/"split_assignments.csv"))
    (OUT/"selection.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    print("LOCKED",e.digest(OUT/"selection.json"),plan["weights"],flush=True)

def test_report():
    plan=json.loads((OUT/"selection.json").read_text())
    assert plan["configurations"]==CONFIGS
    assert plan["split_hash"]==e.digest(HOLD/"split_assignments.csv")
    assert plan["prior_results"]==e.digest(PREVIOUS/"selection.json")
    (OUT/"fitted_test").mkdir(exist_ok=True)
    names=plan["selected"]
    batch([(name,-1) for name in names])
    earlier=pd.read_csv(PREVIOUS/"test_predictions.csv",encoding="utf-8-sig")
    assert earlier.sample_id.equals(e.TEST.sample_id) and earlier.doi_group.equals(e.TEST.doi_group)
    assert set(e.TRAIN.doi_group).isdisjoint(earlier.doi_group)
    truth=e.TEST[LABEL].to_numpy()
    np.testing.assert_allclose(truth,earlier[LABEL],rtol=0,atol=1e-12)
    p={name:np.load(OUT/"fitted_test"/f"{name}.npy") for name in names}
    p["Previous_training_blend"]=earlier.Global_blend.to_numpy()
    p["Previous_best"]=earlier.New_and_prior_blend.to_numpy()
    p["Previous_best_single"]=earlier.poly_ridge_350.to_numpy()
    p["New_blend"]=sum(p[k]*w for k,w in plan["weights"].items())
    p["Equal_blend_with_previous_best"]=.5*(p["New_blend"]+p["Previous_best"])
    results=pd.DataFrame([dict(model=k,n=len(truth),pearson_r=pearsonr(truth,v).statistic,
                              mae_pce_pp=mean_absolute_error(truth,v),rmse_pce_pp=root_mean_squared_error(truth,v),
                              r_squared=r2_score(truth,v)) for k,v in p.items()])
    results.sort_values("pearson_r",ascending=False,inplace=True)
    table=e.TEST[e.old.KEYS+[LABEL]].assign(**p)
    table.to_csv(OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    results.to_csv(OUT/"test_scores.csv",index=False)
    print(results.to_string(index=False),flush=True)
    groups,labels=pd.factorize(e.TEST.doi_group)
    assert len(truth)==1254 and len(labels)==136
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(labels),np.repeat(1/len(labels),len(labels)),size=5000)
    def boot(v):
        totals=np.column_stack([np.bincount(groups,weights=x,minlength=len(labels))
                              for x in (np.ones_like(truth),truth,v,truth**2,v**2,truth*v)])
        n,sx,sy,qx,qy,xy=(weights@totals).T
        return (n*xy-sx*sy)/np.sqrt((n*qx-sx*sx)*(n*qy-sy*sy))
    baseline=boot(p["Previous_best"])
    intervals={}
    for k,v in p.items():
        intervals[k]=np.quantile(boot(v)-baseline,[.025,.975]).tolist()
    (OUT/"delta_intervals.json").write_text(json.dumps(intervals,indent=2))
    print("Selected by training validation",plan["main_single"],flush=True)
    print("Top differences from previous best", {k:intervals[k] for k in results.model.head(4)},flush=True)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    if sys.argv[1]=="validation":
        group_validate()
    elif sys.argv[1]=="report":
        test_report()
