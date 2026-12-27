"""Parameter search confined to the original training records."""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

OUT = Path(__file__).resolve().parent
HOLD = OUT.parent
PREV = HOLD / "estimators"
sys.path.insert(0,str(PREV))
import compare as old
base = old.base
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning

WORKERS = 10
SEED = 42
FAMILIES = ("GBRT","XGBoost","LightGBM","CatBoost","ExtraTrees","ElasticNet","Ridge")
CHECKPOINTS = {
    "GBRT": [60,100,150,200,240,300,380],
    "XGBoost": [100,160,240,340,450,600,760],
    "LightGBM": [100,180,260,380,530,700,900],
    "CatBoost": [120,200,320,480,650,800],
}
def write_json(path, content):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)

def rows():
    prior=json.loads((PREV/"experiment.json").read_text())
    assert hashlib.sha256(old.SOURCE.read_bytes()).hexdigest()==prior["source_sha256"]
    assert hashlib.sha256((HOLD/"split_assignments.csv").read_bytes()).hexdigest()==prior["original_split_sha256"]
    train, _ = old.read_frames()
    return train

def grids():
    grid={k:[] for k in FAMILIES}
    for depth, lr, fraction, leaf, sample, loss in [
        (3,.06,.4,4,1.,"squared_error"), (2,.08,.16,8,.90,"squared_error"),
        (3,.08,.12,4,.85,"squared_error"), (4,.06,.13,6,.90,"squared_error"),
        (4,.055,.23,10,.85,"squared_error"), (5,.05,.1,6,.80,"squared_error"),
        (6,.04,.08,10,.90,"squared_error"), (7,.04,.055,4,.8,"squared_error"),
        (3,.065,.18,12,.85,"huber"), (4,.065,.08,8,.85,"huber"),
        (5,.048,.055,12,.8,"huber"), (3,.095,.08,16,.75,"squared_error"),
        (4,.085,.06,15,.8,"squared_error"), (5,.06,.055,3,.85,"squared_error"),
        (3,.07,.24,10,1.,"squared_error"), (4,.075,.16,4,1.,"squared_error")]:
        grid["GBRT"].append(dict(max_depth=depth,learning_rate=lr,max_features=fraction,
                            min_samples_leaf=leaf,subsample=sample,loss=loss))
    for family in ("XGBoost","LightGBM","CatBoost","ExtraTrees"):
        previous=json.loads((PREV/(family+".json")).read_text())["selected"]
        for k in ("iterations","n_estimators"):
            if family!="ExtraTrees":
                previous.pop(k,None)
        grid[family].append(previous)
    rng=np.random.default_rng(20261215)
    def draw(*choices):
        return choices[int(rng.integers(len(choices)))]
    for _ in range(19):
        grid["XGBoost"].append(dict(max_depth=draw(3,4,5,6,7,8),
            learning_rate=draw(.03,.04,.055,.075,.1), min_child_weight=draw(3,6,10,15,24),
            reg_lambda=draw(1,4,8,16,30),reg_alpha=draw(0,.1,.5,1,3),
            subsample=draw(.68,.8,.9,1.),colsample_bytree=draw(.15,.28,.45,.65,.85),
            gamma=draw(0,.05,.3,1.0)))
    for _ in range(23):
        depth=draw(4,5,6,7,8)
        grid["LightGBM"].append(dict(num_leaves=min(2**depth,draw(8,12,16,23,31,42)),
            max_depth=depth,learning_rate=draw(.025,.04,.055,.075,.09),
            min_child_samples=draw(8,12,18,25,35,50),reg_lambda=draw(2.,6.,12.,20.,30.),
            reg_alpha=draw(0.,.1,.35,.7,1.5),subsample=draw(.7,.85,1.),
            colsample_bytree=draw(.15,.25,.45,.65,.9),
            objective=draw("regression","regression","regression","regression_l1")))
    for depth,lr,l2,rsm,random_strength in [
        (5,.08,6,.3,1.),(6,.045,10,.2,.8),(7,.045,6,.3,1.5),
        (8,.05,9,.22,1.),(5,.065,3,.7,1.5),(6,.065,8,.45,2.),(4,.085,5,.45,.6)]:
        grid["CatBoost"].append(dict(depth=depth,learning_rate=lr,l2_leaf_reg=l2,
            rsm=rsm,random_strength=random_strength))
    for fraction,leaf,depth in [(.075,1,None),(.12,2,22),(.15,4,None),(.08,5,19),(.2,8,18)]:
        grid["ExtraTrees"].append(dict(max_features=fraction,min_samples_leaf=leaf,
                                       max_depth=depth,n_estimators=240))
    for a,l in [(.08,.1),(.05,.1),(.12,.10),(.15,.035),(.20,.05),(.25,.025),
                (.12,.25),(.075,.25),(.04,.35),(.06,.05),(.035,.15),(.1,.015)]:
        grid["ElasticNet"].append(dict(alpha=a,l1_ratio=l))
    for a in (10.,30.,100.,300.,600.,1000.,2000.,4000.):
        grid["Ridge"].append(dict(alpha=a))
    return grid

def prepare():
    train=rows()
    fold=np.full(len(train),-1)
    for i,(a,b) in enumerate(GroupKFold(n_splits=3).split(train,groups=train.doi_group)):
        assert set(train.doi_group.iloc[a]).isdisjoint(train.doi_group.iloc[b])
        fold[b]=i
    assert set(fold)=={0,1,2}
    train[old.KEYS].assign(validation_block=fold).to_csv(OUT/"inner_assignment.csv",index=False)
    grid=grids()
    assert all(len(g)==len({json.dumps(p,sort_keys=True) for p in g}) for g in grid.values())
    write_json(OUT/"plan.json",{"grid":grid,"tree_checkpoints":CHECKPOINTS,
        "source":old.META["source"],"source_sha256":old.META["source_sha256"],
        "features":old.INPUTS,"metric":"max mean validation Pearson r, ties min MAE",
        "validation_groups":3,"sample_counts":np.bincount(fold).tolist(),
        "random_seed":SEED,"search_seed":20261215})
    print("training size",len(train),"blocks",np.bincount(fold),"configurations",
          {k:len(v) for k,v in grid.items()},flush=True)

def encode(train,valid,family):
    if family=="GBRT":
        # Match the original GBRT layout, including the two constant parsing flags.
        train=train.assign(parse_flag_donor=0,parse_flag_acceptor=0)
        valid=valid.assign(parse_flag_donor=0,parse_flag_acceptor=0)
    if family=="LightGBM":
        valid=valid.copy()
        for c in base.CATEGORICAL:
            valid[c]=valid[c].where(valid[c].isin(train[c]))
    return old.matrices(train,valid,family)

@lru_cache(maxsize=1)
def train_features():
    frame=rows()
    ids=pd.read_csv(OUT/"inner_assignment.csv")
    assert ids.sample_id.equals(frame.sample_id)
    return old.featurize(frame),frame[base.LABEL].to_numpy(dtype=float),ids.validation_block.to_numpy()

@lru_cache(maxsize=3)
def block_matrices(kind,block):
    table,y,fold=train_features()
    a=fold!=block
    b=~a
    first,second=encode(table.loc[a],table.loc[b],kind)
    return first,second,y[a],y[b]

def model_for(family,params):
    if family=="GBRT":
        return base.model_for(family).set_params(**params)
    if family=="Ridge":
        return Ridge(**params)
    if family=="ElasticNet":
        return ElasticNet(**params,max_iter=10000)
    model=old.regressor(family,params)
    return model.set_params(**({"thread_count":2} if family=="CatBoost" else {"n_jobs":2}))

def fit(model,family,x,y):
    kwargs={}
    if family=="LightGBM":
        kwargs["categorical_feature"]=base.CATEGORICAL
    elif family=="CatBoost":
        kwargs["cat_features"]=base.CATEGORICAL
    model.fit(x,y,**kwargs)

def with_trees(family,p,n):
    if not n:
        return p.copy()
    field="iterations" if family=="CatBoost" else "n_estimators"
    return {**p,field:int(n)}

def predict_steps(family,model,x,steps):
    if family=="GBRT":
        for n,pred in enumerate(model.staged_predict(x),start=1):
            if n in steps:
                yield n,pred
        return
    for n in steps:
        kwargs={}
        if family=="CatBoost":
            kwargs["ntree_end"]=n
        if family=="LightGBM":
            kwargs["num_iteration"]=n
        if family=="XGBoost":
            kwargs["iteration_range"]=(0,n)
        yield n,model.predict(x,**kwargs)

def run_one(item):
    family,i,block,params=item
    tag=f"{family}_{i:02d}_{block}"
    path=OUT/"search"/(tag+".npz")
    if path.exists():
        return tag
    warnings.filterwarnings("error", category=ConvergenceWarning)
    start=time.monotonic()
    kind={"ExtraTrees":"XGBoost","Ridge":"ElasticNet"}.get(family,family)
    train,valid,y,truth=block_matrices(kind,block)
    steps=CHECKPOINTS.get(family,[0])
    model=model_for(family,with_trees(family,params,max(steps)))
    fit(model,family,train,y)
    result=list(predict_steps(family,model,valid,steps))
    assert [k for k,v in result]==steps
    predictions=np.vstack([np.asarray(pred).reshape(-1) for k,pred in result])
    assert predictions.shape==(len(steps),len(truth)) and np.isfinite(predictions).all()
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f,pred=predictions,steps=steps,seconds=time.monotonic()-start)
    tmp.replace(path)
    return tag

def run():
    (OUT/"search").mkdir(exist_ok=True)
    if not (OUT/"plan.json").exists():
        prepare()
    plan=json.loads((OUT/"plan.json").read_text())
    items=[(name,i,block,params) for name,grid in plan["grid"].items()
           for i,params in enumerate(grid) for block in range(3)]
    np.random.default_rng(42).shuffle(items)
    completed=0
    failures=[]
    print("jobs",len(items),flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        tasks={pool.submit(run_one,x):x for x in items}
        for task in as_completed(tasks):
            try:
                tag=task.result()
                completed+=1
                if completed%10==0 or completed<4:
                    print("done",completed,tag,flush=True)
            except Exception as exc:
                print("ERROR",tasks[task][:3],repr(exc),flush=True)
                failures.append(tasks[task][:3])
    print("finished",completed,"failed",len(failures),flush=True)
    if failures:
        raise ValueError(failures)
    (OUT/"search.done").write_text(str(completed),encoding="utf-8")

if __name__=="__main__":
    run()
