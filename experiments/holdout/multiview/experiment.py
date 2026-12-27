"""Frozen DOI holdout comparison using only features calculated from the two input sheets."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import pearsonr
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from features import (OUT,HOLD,base,old,encode,fit,model_for,frozen_choices,digest,load,
                      Features,fingerprint_frame,exact_statistics,process_groups)

TRAIN,TEST,REFERENCE,ASSIGNMENT,DATA,PROCESS,FLAGS,IDS,VIEWS=load()
N=len(TRAIN)
BLOCK=ASSIGNMENT.validation_block.to_numpy()
LABEL=base.LABEL
SET=Features(PROCESS,FLAGS,IDS,DATA.doi_group,VIEWS,np.r_[TRAIN[LABEL].to_numpy(),np.full(len(TEST),np.nan)])
PREV=frozen_choices()
FAMILIES=("GBRT","XGBoost","LightGBM","CatBoost")
CONFIGS={}

def put(name, family, view, method="direct", balance=True, **params):
    CONFIGS[name]=dict(family=family,view=view,method=method,balance=balance,params=params)

for family,view in (("GBRT","morgan"),("XGBoost","morgan"),("LightGBM","cdk8"),("CatBoost","cdk7")):
    put(f"reference_{family}",family,view)
for a in ("morgan","cdk8","morgan+cdk8"):
    for family in ("LightGBM","XGBoost","CatBoost"):
        put("identity_"+family+"_"+a.replace("+","_"),family,a,"identity")
for a in ("morgan+cdk8","cdk7+cdk8","morgan+cdk8+ecfp4"):
    for family in ("LightGBM","XGBoost"):
        put("join_"+family+"_"+a.replace("+","_"),family,a)
put("context_LightGBM","LightGBM","morgan+cdk8","context",num_leaves=31,learning_rate=.035,n_estimators=450,min_child_samples=30)
put("context_XGBoost","XGBoost","morgan+cdk8","context",max_depth=4,n_estimators=400)
put("context_CatBoost","CatBoost","cdk8","context",depth=6,iterations=500)
put("rowmean_LightGBM","LightGBM","cdk8","context",False)
put("rowmean_XGBoost","XGBoost","morgan+cdk8","context",False)
put("residual_LightGBM","LightGBM","cdk8","residual",num_leaves=23,n_estimators=450,learning_rate=.035)
put("residual_XGBoost","XGBoost","morgan+cdk8","residual",max_depth=4,n_estimators=430)
put("residual_CatBoost","CatBoost","morgan+cdk8","residual",depth=6,iterations=500)
for view in ("cdk8","morgan+cdk8","morgan+cdk8+ecfp4"):
    for alpha, scale in ((90,3),(220,6),(450,9)):
        put("exactRidge_"+view.replace("+","_")+"_"+str(alpha),"RidgeID",view,"ridge",alpha=alpha,scale=scale)
put("pairCorrection_LightGBM","LightGBM","cdk8","correction",num_leaves=20,n_estimators=500,learning_rate=.035)
put("pairCorrection_XGBoost","XGBoost","morgan","correction",max_depth=4,n_estimators=330)
put("identity_LightGBM_robust","LightGBM","morgan+cdk8","identity",objective="regression_l1",learning_rate=.035,n_estimators=500)

def row_precision(frame,names):
    return frame[names].to_numpy(dtype=float)

def matrices(train, other, name, config):
    x, z = (fingerprint_frame(rows, config["view"]) for rows in (train,other))
    method=config["method"]
    offset_x=np.zeros(len(x))
    offset_z=np.zeros(len(z))
    if method in ("identity","context","residual"):
        contextual=method!="identity"
        args=(contextual,config["balance"])
        extra_x, _=exact_statistics(train,train,args[0],True,args[1])
        extra_z, _=exact_statistics(train,other,args[0],False,args[1])
        if method=="residual":
            offset_x=extra_x["Pair_local_pce"].to_numpy()
            offset_z=extra_z["Pair_local_pce"].to_numpy()
        x=pd.concat([x,extra_x],axis=1)
        z=pd.concat([z,extra_z],axis=1)
    if name=="GBRT":
        x=x.assign(parse_flag_donor=0,parse_flag_acceptor=0)
        z=z.assign(parse_flag_donor=0,parse_flag_acceptor=0)
    if name=="RidgeID":
        f,g=encode(x,z,"ElasticNet")
        ids1,ids2=process_groups(train,True),process_groups(other,True)
        encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=True,dtype=np.float64)
        w=encoder.fit_transform(ids1)
        v=encoder.transform(ids2)
        column_scales=np.repeat([config["params"]["scale"]]*3+[config["params"]["scale"]*.45]*(len(ids1.columns)-3),
                                [len(c) for c in encoder.categories_])
        return (sparse.hstack([sparse.csr_matrix(f),w.multiply(column_scales)],format="csr"),
                sparse.hstack([sparse.csr_matrix(g),v.multiply(column_scales)],format="csr"),
                offset_x,offset_z)
    if name=="LightGBM":
        for column in base.CATEGORICAL:
            z[column]=z[column].where(z[column].isin(x[column]))
    a,b=encode(x,z,name)
    return a,b,offset_x,offset_z

def predict(train,other,config):
    name=config["family"]
    x,z,offset_x,offset_z=matrices(train,other,name,config)
    if name=="RidgeID":
        reg=Ridge(alpha=config["params"]["alpha"], solver="lsqr",tol=3e-5)
        reg.fit(x,train.y)
        return reg.predict(z)
    params={**PREV["models"][name]["parameters"],**config["params"]}
    if config["view"]=="morgan+cdk8+ecfp4" and name=="XGBoost":
        params["colsample_bytree"]=.12
    reg=model_for(name,params)
    fit(reg,name,x,train.y-offset_x)
    prediction=np.asarray(reg.predict(z),dtype=float).reshape(-1)+offset_z
    if config["method"]=="correction":
        # Training residuals supply only a secondary, heavily shrunk exact-ID correction.
        train_fit=reg.predict(x)
        residuals=Features(train.process,train.flags,train.identities,train.doi,train.views,train.y-train_fit)
        stats,_=exact_statistics(residuals,other,False,False,True)
        prediction=prediction+.85*stats["Pair_pce"].to_numpy()
    return prediction

def run_one(job):
    name,block=job
    started=time.monotonic()
    config=CONFIGS[name]
    if block>=0:
        fit_idx=np.flatnonzero(BLOCK!=block)
        held_idx=np.flatnonzero(BLOCK==block)
        destination=OUT/"folds"/f"{name}.{block}.npy"
    else:
        fit_idx=np.arange(N)
        held_idx=np.arange(N,N+len(TEST))
        destination=OUT/"final"/f"{name}.npy"
    if destination.exists():
        return name,block
    assert set(SET.doi.iloc[fit_idx]).isdisjoint(SET.doi.iloc[held_idx])
    predicted=predict(SET.slice(fit_idx),SET.slice(held_idx),config)
    assert predicted.shape==(len(held_idx),) and np.isfinite(predicted).all()
    pending=destination.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.save(stream,predicted)
    pending.replace(destination)
    print("done",name,block,round(time.monotonic()-started,1),flush=True)
    return name,block

def batch(jobs):
    workers=int(os.environ.get("OPV_WORKERS",8))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run_one,job):job for job in jobs}
        errors=[]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                errors.append(futures[future])
                traceback.print_exc()
    if errors:
        raise RuntimeError(errors)

def coverage(fit_rows,other):
    known=process_groups(fit_rows,False)
    query=process_groups(other,False)
    pair=query.Pair.isin(known.Pair)
    donor=query.Donor.isin(known.Donor)
    acceptor=query.Acceptor.isin(known.Acceptor)
    return np.select([pair,donor&acceptor,donor|acceptor],
        ["pair seen","both seen separately","one seen"],default="neither seen")

def learn_weights(matrix,y,regularization):
    xc=matrix-matrix.mean(axis=0)
    yc=y-y.mean()
    gram=xc.T@xc
    cov=xc.T@yc/np.linalg.norm(yc)
    n=xc.shape[1]
    start=np.ones(n)/n
    def objective(w):
        return -(w@cov)/np.sqrt(w@gram@w)+regularization*np.dot(w,w)
    res=minimize(objective,start,bounds=[(0,1)]*n,method="SLSQP",
                 constraints=[{"type":"eq","fun":lambda w:w.sum()-1}],options={"ftol":1e-11})
    assert res.success,res.message
    weights=np.where(res.x<1e-7,0,res.x)
    return weights/weights.sum()

def reported_process_count(frame):
    numerics=base.PROCESS_NUMERIC+["Spin_first_rpm"]
    return (frame[numerics].notna().sum(axis=1)+
            frame[base.CATEGORICAL].ne(base.MISSING).sum(axis=1)).to_numpy()

def validation():
    (OUT/"folds").mkdir(exist_ok=True)
    rng=np.random.default_rng(42)
    jobs=[(name,fold) for name in CONFIGS for fold in range(3)]
    rng.shuffle(jobs)
    print("VALIDATION",len(CONFIGS),len(jobs),flush=True)
    batch(jobs)
    y=SET.y[:N]
    predictions={}
    sample_coverage=np.empty(N,dtype=object)
    for b in range(3):
        train=SET.slice(np.flatnonzero(BLOCK!=b))
        oth=SET.slice(np.flatnonzero(BLOCK==b))
        sample_coverage[BLOCK==b]=coverage(train,oth)
    scores=[]
    for name in CONFIGS:
        oof=np.empty(N)
        for b in range(3):
            oof[BLOCK==b]=np.load(OUT/"folds"/f"{name}.{b}.npy")
        rs=[pearsonr(y[BLOCK==b],oof[BLOCK==b]).statistic for b in range(3)]
        scores.append({"name":name,"mean_r":np.mean(rs),"pooled_r":pearsonr(y,oof).statistic,
                       **{f"r{b}":r for b,r in enumerate(rs)}})
        predictions[name]=oof
    ranking=pd.DataFrame(scores).sort_values("mean_r",ascending=False)
    ranking.to_csv(OUT/"validation.csv",index=False)
    print(ranking.head(16).to_string(index=False),flush=True)
    names=[]
    for family in ("RidgeID","GBRT","XGBoost","LightGBM","CatBoost","MLP"):
        winners=[name for name in ranking.name if CONFIGS[name]["family"]==family]
        names.extend(winners[:2])
    names=list(dict.fromkeys(names))
    selected=ranking.name.iloc[0]
    matrix=np.column_stack([predictions[n] for n in names])
    global_weights=learn_weights(matrix,y,.006)
    regime={}
    for label,mask in [("known_pair",sample_coverage=="pair seen"),
                       ("other_pair",sample_coverage!="pair seen")]:
        local=learn_weights(matrix[mask],y[mask],.012)
        averaged=.65*local+.35*global_weights
        regime[label]=dict(zip(names,map(float,averaged)))
    process_count=reported_process_count(SET.process.iloc[:N])
    cut=int(np.median(process_count))
    process_weights={}
    for label,mask in [("more_reported",process_count>=cut),("fewer_reported",process_count<cut)]:
        local=learn_weights(matrix[mask],y[mask],.015)
        process_weights[label]=dict(zip(names,map(float,.6*local+.4*global_weights)))
    blend=matrix@global_weights
    calibration=IsotonicRegression(out_of_bounds="clip").fit(blend,y)
    selected_data={
        "top_single":selected,"shortlist":names,"global":dict(zip(names,map(float,global_weights))),
        "weights_by_pair_coverage":regime, "candidate_settings":CONFIGS,
        "weights_by_process_coverage":process_weights,"process_coverage_cut":cut,
        "calibration":{"x":calibration.X_thresholds_.tolist(),"y":calibration.y_thresholds_.tolist(),
                       "mix":.35},
        "weights_by_process_coverage":process_weights,"process_coverage_cut":cut,
        "calibration":{"x":calibration.X_thresholds_.tolist(),"y":calibration.y_thresholds_.tolist(),
                       "mix":.35},
        "validation_source":"3 grouped DOI blocks within the 6048 training records",
        "test_reference":"fixed 1254 rows", "train_source_digest":digest(old.SOURCE),
        "split_digest":digest(HOLD/"split_assignments.csv"),
    }
    p=OUT/"selection.json"
    if p.exists():
        assert json.loads(p.read_text())==selected_data
    else:
        p.write_text(json.dumps(selected_data,indent=2),encoding="utf-8")
    print("PARAMETERS FROZEN",digest(p),flush=True)

def report():
    plan=json.loads((OUT/"selection.json").read_text())
    assert plan["candidate_settings"]==CONFIGS
    (OUT/"final").mkdir(exist_ok=True)
    names=plan["shortlist"]
    batch([(name,-1) for name in names])
    pred={name:np.load(OUT/"final"/f"{name}.npy") for name in names}
    test_part=SET.slice(np.arange(N,len(DATA)))
    cut=coverage(SET.slice(np.arange(N)),test_part)
    group=cut=="pair seen"
    known_weights=plan["weights_by_pair_coverage"]["known_pair"]
    other_weights=plan["weights_by_pair_coverage"]["other_pair"]
    pred["Global_blend"]=sum(pred[n]*w for n,w in plan["global"].items())
    pred["Coverage_blend"]=np.where(group,sum(pred[n]*w for n,w in known_weights.items()),
                                          sum(pred[n]*w for n,w in other_weights.items()))
    pc=reported_process_count(test_part.process)
    more=plan["weights_by_process_coverage"]["more_reported"]
    fewer=plan["weights_by_process_coverage"]["fewer_reported"]
    pred["Process_coverage_blend"]=np.where(pc>=plan["process_coverage_cut"],
        sum(pred[n]*w for n,w in more.items()),sum(pred[n]*w for n,w in fewer.items()))
    cal=plan["calibration"]
    raw=pred["Global_blend"]
    pred["Calibrated_blend"]=(1-cal["mix"])*raw+cal["mix"]*np.interp(raw,cal["x"],cal["y"])
    pred["Earlier_CDK8_blend"]=REFERENCE["CDK-path8:Blend"].to_numpy()
    # A fixed equal-weight average with the prior CDK benchmark, chosen before scoring.
    pred["New_and_prior_blend"]=.5*(pred["Global_blend"]+pred["Earlier_CDK8_blend"])
    y=TEST[LABEL].to_numpy()
    def score(p,mask):
        z=y[mask]
        q=p[mask]
        return dict(n=len(q),pearson_r=pearsonr(z,q).statistic,mae_pce_pp=mean_absolute_error(z,q),
                    rmse_pce_pp=root_mean_squared_error(z,q),r_squared=r2_score(z,q))
    full=np.ones(len(y),dtype=bool)
    results=pd.DataFrame([dict(model=name,**score(p,full)) for name,p in pred.items()])
    table=TEST[old.KEYS+[LABEL]].assign(coverage=cut,**pred)
    assert table.sample_id.equals(REFERENCE.sample_id) and table.doi_group.equals(REFERENCE.doi_group)
    np.testing.assert_allclose(REFERENCE[LABEL],y,rtol=0,atol=1e-12)
    assert results.n.eq(1254).all()
    table.to_csv(OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    results.to_csv(OUT/"test_scores.csv",index=False)
    by_coverage=[]
    for name,p in pred.items():
        for label in np.unique(cut):
            by_coverage.append(dict(model=name,coverage=label,**score(p,cut==label)))
    pd.DataFrame(by_coverage).to_csv(OUT/"test_by_coverage.csv",index=False)
    groups,doi=pd.factorize(TEST.doi_group)
    assert len(doi)==136 and len(y)==1254
    rng=np.random.default_rng(42)
    w=rng.multinomial(len(doi),np.full(len(doi),1/len(doi)),5000)
    def boot(p):
        vectors=np.column_stack([np.bincount(groups,weights=v,minlength=len(doi))
                                 for v in (np.ones_like(y),y,p,y*y,p*p,y*p)])
        n,sx,sy,qx,qy,sxy=(w@vectors).T
        return (n*sxy-sx*sy)/np.sqrt((n*qx-sx*sx)*(n*qy-sy*sy))
    prior=boot(pred["Earlier_CDK8_blend"])
    intervals=[]
    for name,p in pred.items():
        r=boot(p)
        low,high=np.quantile(r,[.025,.975])
        dlow,dhigh=np.quantile(r-prior,[.025,.975])
        intervals.append(dict(model=name,r_low=low,r_high=high,delta_r_low=dlow,delta_r_high=dhigh))
    pd.DataFrame(intervals).to_csv(OUT/"test_intervals.csv",index=False)
    print(results.sort_values("pearson_r",ascending=False).to_string(index=False),flush=True)
    print(pd.Series(cut).value_counts().to_string(),flush=True)
    print("Primary single",plan["top_single"],"threshold 0.83",results.pearson_r.max()>.83,flush=True)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    if sys.argv[1]=="validation":
        validation()
    elif sys.argv[1]=="report":
        report()
    else:
        raise ValueError(sys.argv[1])
