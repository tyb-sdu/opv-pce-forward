"""Compare frozen OPV model configurations on the five existing stratified splits.

For the CDK ridge control, compare row shuffle with and without PCE strata,
and compare with the frozen DOI holdout at both original and equal train size.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from hashlib import sha256
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score

ROOT=Path(__file__).resolve().parent
HOLD=ROOT.parent
PRIOR=HOLD/"stratified"
sys.path.insert(0,str(PRIOR))
import compare_stratified as original

core=original.core
e=core.e
roles=core.roles
base=e.base
Y=original.Y
SAMPLES=e.DATA[original.KEYS].reset_index(drop=True)
SEEDS=original.SEEDS
PREVIOUS_VARIANTS=json.loads((HOLD/"estimators"/"experiment.json").read_text())
CONFIGURATIONS={
    "LightGBM_CDK": dict(family="LightGBM",view="cdk8",method="direct",params={}),
    "CatBoost_CDK": dict(family="CatBoost",view="cdk8",method="direct",params={}),
    "ExtraTrees_CDK": dict(family="ExtraTrees",view="cdk8",method="direct",params={}),
    "ElasticNet_CDK": dict(family="ElasticNet",view="cdk8",method="direct",params={}),
    "CatBoost_Morgan": dict(family="CatBoost",view="morgan",method="direct",params={}),
    "RandomForest_CDK": dict(family="RandomForest",view="cdk8",method="direct",params={}),
    "HistGBR_CDK": dict(family="HistGBR",view="cdk8",method="direct",params={}),
}
SELECTED_MORE_MODELS=HOLD/"estimators"
PRIOR_MODELS=["CDK_selected_ensemble","CDK_role_ridge","XGBoost_tuned_Morgan","GBRT_original_Morgan"]
CONTROL="CDK_ridge"
PRIOR_PARAMS=core.CONFIGS["Reference_CDK_ridge"]
def stored_params(name):
    return json.loads((SELECTED_MORE_MODELS/f"{name}.json").read_text())["selected"]

def obtain_indices(seed):
    a,b=original.split(seed)
    f=pd.read_csv(PRIOR/"splits"/f"assignment_{seed}.csv",encoding="utf-8-sig")
    test_ids=f.loc[f.set.eq("test"),"sample_id"].reset_index(drop=True)
    train_ids=f.loc[f.set.eq("train"),"sample_id"].reset_index(drop=True)
    assert test_ids.equals(SAMPLES.sample_id.iloc[b].reset_index(drop=True))
    assert train_ids.equals(SAMPLES.sample_id.iloc[a].reset_index(drop=True))
    return a,b

def features(a,b):
    pa,pb=e.SET.slice(a),e.SET.slice(b)
    train=e.Features(pa.process,pa.flags,pa.identities,pa.doi,pa.views,Y[a])
    test=e.Features(pb.process,pb.flags,pb.identities,pb.doi,pb.views,np.full(len(b),np.nan))
    assert np.isfinite(train.y).all() and np.isnan(test.y).all()
    return train,test

def metric(y,p):
    assert p.shape==y.shape and np.isfinite(p).all()
    return dict(n=len(y),pearson_r=float(pearsonr(y,p).statistic),
                mae_pce_pp=float(mean_absolute_error(y,p)),
                rmse_pce_pp=float(root_mean_squared_error(y,p)),r_squared=float(r2_score(y,p)))

def add_stats(y,p,tag,mask):
    if mask.sum()<3 or np.ptp(y[mask])==0 or np.ptp(p[mask])==0:
        return dict(subgroup=tag,n=int(mask.sum()),pearson_r=None,
                    mae_pce_pp=float(np.abs(y[mask]-p[mask]).mean()) if mask.any() else None,
                    truth_sd=float(y[mask].std()) if mask.any() else None)
    return dict(subgroup=tag,truth_sd=float(y[mask].std()),**metric(y[mask],p[mask]))

def predict(cfg, train, test):
    name=cfg["family"]
    if name in ("ExtraTrees","ElasticNet","RandomForest","HistGBR"):
        x,z,_,_=e.matrices(train,test,"ElasticNet",cfg)
        if name=="RandomForest":
            model=RandomForestRegressor(**stored_params(name),random_state=42,n_jobs=2)
        elif name=="HistGBR":
            model=HistGradientBoostingRegressor(**stored_params(name),max_bins=63,early_stopping=False,random_state=42)
        else:
            model=e.model_for(name,e.PREV["models"][name]["parameters"])
        model.fit(x,train.y)
        v=model.predict(z)
    else:
        v=e.predict(train,test,cfg)
    return np.asarray(v,dtype=float).reshape(-1)

def save_vector(seed, name, phase, a, b):
    t=time.monotonic()
    train,test=features(a,b)
    prediction=predict(CONFIGURATIONS[name],train,test) if phase=="model" else np.asarray(
        core.predict(train,test,a,b,PRIOR_PARAMS),dtype=float).reshape(-1)
    assert prediction.shape==(len(b),) and np.isfinite(prediction).all()
    path=ROOT/"pred"/f"{phase}.{seed}.{name}.npy"
    with path.with_suffix(".part").open("wb") as w:
        np.save(w,prediction)
    path.with_suffix(".part").replace(path)
    print("FIT",phase,seed,name,round(time.monotonic()-t,2),flush=True)

def train(job):
    seed,name,phase=job
    if phase=="model":
        a,b=obtain_indices(seed)
    elif phase=="row_plain":
        a,b=train_test_split(np.arange(len(Y)),test_size=.20,random_state=seed)
        a,b=np.sort(a),np.sort(b)
        assert (len(a),len(b))==(5841,1461)
    elif phase=="doi_size_matched":
        # Keep the same original DOI-only test rows, and subsample training to 5,841.
        a=np.sort(np.random.default_rng(seed).choice(e.N,5841,replace=False))
        b=np.arange(e.N,len(Y))
        assert (len(a),len(b))==(5841,1254)
    else:
        raise ValueError(phase)
    assert not np.intersect1d(a,b).size
    save_vector(seed,name,phase,a,b)
    if phase!="model":
        np.savez(ROOT/"pred"/f"{phase}.{seed}.indices.npz",train=a,test=b)

def feature_keys():
    cols=pd.concat([e.SET.process,e.SET.flags,e.SET.identities],axis=1)
    return cols.groupby(list(cols.columns),dropna=False,sort=False).ngroup().to_numpy()

def subgroups(train_ids,test_ids,keys):
    a,b=features(train_ids,test_ids)
    p1,p2=e.process_groups(a,False).Pair,e.process_groups(b,False).Pair
    return {
        "train_DOI":b.doi.isin(a.doi).to_numpy(),
        "train_pair":p2.isin(p1).to_numpy(),
        "train_DOI_and_pair":(b.doi+"\x1f"+p2).isin(a.doi+"\x1f"+p1).to_numpy(),
        "same_recorded_inputs":np.isin(keys[test_ids],keys[train_ids]),
    }

def report():
    keys=feature_keys()
    score_rows=[]
    mechanism=[]
    group_rows=[]
    for seed in SEEDS:
        a,b=obtain_indices(seed)
        ref=pd.read_csv(PRIOR/"splits"/f"test_predictions_{seed}.csv",encoding="utf-8-sig")
        assert ref.sample_id.equals(SAMPLES.sample_id.iloc[b].reset_index(drop=True))
        assert ref.doi_group.equals(SAMPLES.doi_group.iloc[b].reset_index(drop=True))
        np.testing.assert_allclose(ref[base.LABEL],Y[b],atol=1e-12,rtol=0)
        overlap=subgroups(a,b,keys)
        assert np.array_equal(ref.doi_in_train.to_numpy(),overlap["train_DOI"])
        assert np.array_equal(ref.pair_in_train.to_numpy(),overlap["train_pair"])
        added={n:np.load(ROOT/"pred"/f"model.{seed}.{n}.npy") for n in CONFIGURATIONS}
        predictions={n:ref[n].to_numpy(dtype=float) for n in PRIOR_MODELS}
        predictions.update(added)
        t=ref[original.KEYS+[base.LABEL]].copy()
        for grp,mask in overlap.items():
            t[grp]=mask
        for n,p in predictions.items():
            t[n]=p
            score_rows.append(dict(seed=seed,model=n,**metric(Y[b],p)))
        t.to_csv(ROOT/f"test_predictions_{seed}.csv",index=False,encoding="utf-8-sig")
        for n in (*PRIOR_MODELS,"CatBoost_CDK","ExtraTrees_CDK","LightGBM_CDK"):
            p=predictions[n]
            for group,mask in overlap.items():
                for flag,zone in (("overlap",mask),("no_overlap",~mask)):
                    group_rows.append(dict(seed=seed,model=n,**add_stats(Y[b],p,group+"/"+flag,zone)))
        mechanism.append(dict(seed=seed,split="PCE_stratified_rows",train_n=len(a),
                         **metric(Y[b],predictions["CDK_role_ridge"]),**{k:int(v.sum()) for k,v in overlap.items()}))
        for phase in ("row_plain","doi_size_matched"):
            with np.load(ROOT/"pred"/f"{phase}.{seed}.indices.npz") as z:
                ia,ib=z["train"],z["test"]
            p=np.load(ROOT/"pred"/f"{phase}.{seed}.{CONTROL}.npy")
            summary=subgroups(ia,ib,keys)
            mechanism.append(dict(seed=seed,split=phase,train_n=len(ia),**metric(Y[ib],p),
                                  **{k:int(v.sum()) for k,v in summary.items()}))
            SAMPLES.iloc[ib].assign(true_pce=Y[ib],prediction=p,**summary).to_csv(
                ROOT/f"control_{phase}_{seed}.csv",index=False,encoding="utf-8-sig")
    previous=pd.read_csv(HOLD/"conjugation"/"test_predictions.csv",encoding="utf-8-sig")
    a,b=np.arange(e.N),np.arange(e.N,len(Y))
    assert previous.sample_id.equals(SAMPLES.sample_id.iloc[b].reset_index(drop=True))
    summary=subgroups(a,b,keys)
    mechanism.append(dict(seed=0,split="original_DOI_test",train_n=len(a),
                     **metric(Y[b],previous.Reference_CDK_ridge.to_numpy(dtype=float)),**{k:int(v.sum()) for k,v in summary.items()}))

    # On the same row-stratified test set, remove only its DOI groups from training.
    # Score this on seed 42 as a diagnostic with a cleaned validation/test-label boundary.
    a,b=obtain_indices(42)
    held_dois=set(SAMPLES.doi_group.iloc[b])
    remaining=a[~SAMPLES.doi_group.iloc[a].isin(held_dois).to_numpy()]
    assert set(SAMPLES.doi_group.iloc[remaining]).isdisjoint(held_dois)
    summary=subgroups(remaining,b,keys)
    assert len(remaining)<len(a)
    # This is a coverage diagnostic; simultaneous DOI isolation removes many rows.
    (ROOT/"doi_purge_coverage.json").write_text(json.dumps({"seed":42,"retained":len(remaining),
        "removed":len(a)-len(remaining),"original_train":len(a),"test":len(b)},indent=2))

    score=pd.DataFrame(score_rows).sort_values(["seed","model"])
    summary=score.groupby("model").agg(mean_r=("pearson_r","mean"),sd_r=("pearson_r","std"),
        min_r=("pearson_r","min"),max_r=("pearson_r","max"),mean_mae=("mae_pce_pp","mean"),
        mean_rmse=("rmse_pce_pp","mean"),mean_R2=("r_squared","mean")).sort_values("mean_r",ascending=False)
    controls=pd.DataFrame(mechanism)
    control_summary=controls.groupby("split").agg(
        mean_r=("pearson_r","mean"),sd_r=("pearson_r","std"),mean_mae=("mae_pce_pp","mean"),
        mean_train_doi=("train_DOI","mean"),mean_train_pairs=("train_pair","mean"),
        mean_same_DOI_pair=("train_DOI_and_pair","mean"),mean_same_input=("same_recorded_inputs","mean"))
    group_table=pd.DataFrame(group_rows)
    score.to_csv(ROOT/"test_scores_by_seed.csv",index=False)
    summary.to_csv(ROOT/"test_scores_summary.csv")
    controls.to_csv(ROOT/"control_scores_by_seed.csv",index=False)
    control_summary.to_csv(ROOT/"control_scores_summary.csv")
    group_table.to_csv(ROOT/"overlap_subgroup_scores.csv",index=False)
    print("MODEL SUMMARY",summary.round(6).to_string(),sep="\n",flush=True)
    print("CONTROL SUMMARY",control_summary.round(6).to_string(),sep="\n",flush=True)
    print("SEED 42 ENSEMBLE",group_table[(group_table.seed==42)&group_table.model.eq("CDK_selected_ensemble")].round(6).to_string(index=False),sep="\n",flush=True)
    print("COMPLETE",flush=True)

def main():
    core.prepare_data()
    (ROOT/"pred").mkdir(exist_ok=True)
    plan={"seeds":SEEDS,"models":CONFIGURATIONS,"primary_seed":42,
          "split_source":str(PRIOR.relative_to(HOLD)),"input_columns":e.old.INPUTS,
          "source_hash":e.digest(e.old.SOURCE),"controls":["row_plain","doi_size_matched","original_DOI_test"],
          "assignment_hashes":{seed:e.digest(PRIOR/"splits"/f"assignment_{seed}.csv") for seed in SEEDS}}
    (ROOT/"plan.json").write_text(json.dumps(plan,indent=2))
    jobs=[(seed,name,"model") for seed in SEEDS for name in CONFIGURATIONS]
    jobs.extend((seed,CONTROL,p) for seed in SEEDS for p in ("row_plain","doi_size_matched"))
    np.random.default_rng(42).shuffle(jobs)
    with ProcessPoolExecutor(max_workers=8) as pool:
        future={pool.submit(train,job):job for job in jobs}
        for f in as_completed(future):
            try:
                f.result()
            except Exception as exc:
                raise RuntimeError(future[f]) from exc
    report()

if __name__=="__main__":
    main()
