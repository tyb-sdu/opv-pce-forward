"""Freeze search choices and optional ensemble weights using only training rows."""
import json
from collections import defaultdict
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from search import OUT, FAMILIES, CHECKPOINTS, base, rows, write_json, with_trees

def read_candidates():
    plan=json.loads((OUT/"plan.json").read_text())
    train=rows()
    y=train[base.LABEL].to_numpy(dtype=np.float64)
    assignment=pd.read_csv(OUT/"inner_assignment.csv")
    assert assignment.sample_id.equals(train.sample_id)
    assert assignment.groupby("doi_group").validation_block.nunique().eq(1).all()
    fold=assignment.validation_block.to_numpy()
    result=[]
    scores={}
    for name,configurations in plan["grid"].items():
        for index,params in enumerate(configurations):
            steps=CHECKPOINTS.get(name,[0])
            prediction=np.full((len(steps),len(y)),np.nan)
            for b in range(3):
                path=OUT/"search"/f"{name}_{index:02d}_{b}.npz"
                with np.load(path) as z:
                    assert z["steps"].tolist()==steps
                    prediction[:,fold==b]=z["pred"]
            assert np.isfinite(prediction).all()
            for n,pred in zip(steps,prediction):
                block_scores=[base.metrics(y[fold==b],pred[fold==b]) for b in range(3)]
                entry={"name":name,"option":index,"trees":n,"parameters":with_trees(name,params,n)}
                for b,block in enumerate(block_scores):
                    entry[f"r{b}"]=block["pearson_r"]
                entry["mean_r"]=float(np.mean([s["pearson_r"] for s in block_scores]))
                entry["mean_mae"]=float(np.mean([s["mae_pce_pp"] for s in block_scores]))
                result.append(entry)
                scores[(name,index,n)]=pred.copy()
    return train,y,fold,result,scores

def weights_for(matrix,y,fold):
    # Learn one fixed non-negative blend, with a small penalty for concentrated weights.
    groups=[]
    for b in range(3):
        x=matrix[fold==b]
        z=y[fold==b]
        xc=x-x.mean(axis=0)
        zc=z-z.mean()
        groups.append((xc.T@xc,xc.T@zc/np.linalg.norm(zc)))
    def loss(w):
        correlations=[(w@cov)/np.sqrt(w@gram@w) for gram,cov in groups]
        return -np.mean(correlations) + .002*(w@w)
    k=matrix.shape[1]
    start=np.full(k,1/k)
    fit=minimize(loss,start,method="SLSQP",bounds=[(0,1)]*k,
                 constraints=[{"type":"eq","fun":lambda w:w.sum()-1}],
                 options={"ftol":1e-12,"maxiter":1000})
    assert fit.success,fit.message
    w=np.where(fit.x<1e-8,0,fit.x)
    return w/w.sum()

def choose():
    assert (OUT/"search.done").is_file()
    train,y,fold,results,predictions=read_candidates()
    table=pd.DataFrame(results)
    table["parameters"]=table["parameters"].map(json.dumps)
    table.to_csv(OUT/"validation_scores.csv",index=False)
    selected={}
    columns=[]
    for name in FAMILIES:
        candidates=[rec for rec in results if rec["name"]==name]
        best=max(candidates,key=lambda rec:(rec["mean_r"],-rec["mean_mae"]))
        selected[name]=best
        columns.append(predictions[(name,best["option"],best["trees"])])
        print(name, len(candidates),best["option"],best["trees"],round(best["mean_r"],5),flush=True)
    cols=np.column_stack(columns)
    assert np.isfinite(cols).all()
    w=weights_for(cols,y,fold)
    ensemble=dict(zip(FAMILIES,map(float,w)))
    print("weights",json.dumps({k:round(v,4) for k,v in ensemble.items()}),flush=True)
    choice={"models":selected, "ensemble":ensemble, "candidates":len(results),
            "weight_method":"nonnegative sum 1, maximize mean validation r minus 0.002 times squared weight norm",
            "plan_sha256":sha256((OUT/"plan.json").read_bytes()).hexdigest()}
    file=OUT/"selected.json"
    if file.exists():
        assert json.loads(file.read_text())==choice
    else:
        write_json(file,choice)
    print("selection locked",sha256(file.read_bytes()).hexdigest()[:16],len(results),flush=True)

if __name__=="__main__":
    choose()
