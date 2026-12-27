"""Compare the same OPV models under a row-level, PCE-stratified 80/20 split."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import StratifiedShuffleSplit

OUT=Path(__file__).resolve().parent
HOLD=OUT.parent
CORE=HOLD/"conjugation"
sys.path.insert(0,str(CORE))
import compare_cores as core

e=core.e
base=e.base
Y=e.DATA[base.LABEL].to_numpy(dtype=float)
KEYS=e.old.KEYS
SEEDS=(42,103,2026,31415,92821)
LABELS=[f"[{v}, {v+2})" for v in range(0,18,2)]+["[18, +inf)"]
BOUNDS=[*range(0,20,2),np.inf]
BIN=pd.cut(Y,bins=BOUNDS,labels=LABELS,right=False,include_lowest=True)
assert not pd.isna(BIN).any() and len(Y)==7302
assert (pd.Series(BIN).value_counts()>5).all()
PREVIOUS=json.loads((CORE/"selection.json").read_text())
assert PREVIOUS["split_sha256"]==e.digest(HOLD/"split_assignments.csv")
assert PREVIOUS["source_sha256"]==e.digest(e.old.SOURCE)
BASELINES={
    "CDK_role_ridge": ("conjugation", "Reference_CDK_ridge"),
    "CDK_selected_ensemble": ("conjugation", "Fixed_average_with_reference"),
    "XGBoost_tuned_Morgan": ("tuning", "XGBoost"),
    "GBRT_original_Morgan": (".","GBRT"),
}
ACTIVE_BLEND={k:float(v) for k,v in PREVIOUS["blend_weights"].items() if v>0}
assert np.isclose(sum(ACTIVE_BLEND.values()),1,atol=1e-10,rtol=0)
assert all(core.CONFIGS[k]==PREVIOUS["configurations"][k]
           for k in {*ACTIVE_BLEND,"Reference_CDK_ridge"})
assert set(e.old.INPUTS)==set(e.old.META["input_columns"])
assert e.DATA.sample_id.is_unique and e.DATA.doi_group.nunique()==676
assert e.DATA.source_workbook.nunique()==2

def split(seed):
    s=StratifiedShuffleSplit(n_splits=1,test_size=.20,random_state=seed)
    a,b=next(s.split(np.zeros(len(Y)),BIN.codes))
    a,b=np.sort(a),np.sort(b)
    assert (len(a),len(b))==(5841,1461) and not np.intersect1d(a,b).size
    assert np.array_equal(np.sort(np.r_[a,b]),np.arange(len(Y)))
    assert set(BIN.codes[a])==set(BIN.codes[b])==set(range(len(LABELS)))
    return a,b

def read_old_results():
    rows={}
    for name,(folder,old_name) in BASELINES.items():
        path=HOLD/folder/"test_scores.csv"
        if folder==".":
            row=json.loads(path.with_suffix(".json").read_text())[old_name]
        else:
            table=pd.read_csv(path)
            row=table.set_index("model").loc[old_name].to_dict()
        assert int(row["n"])==1254
        rows[name]=dict(old_r=float(row["pearson_r"]),old_mae=float(row["mae_pce_pp"]))
    return rows

def evaluate_predictions(y,p):
    assert p.shape==y.shape and np.isfinite(p).all()
    return {"n":len(y),"pearson_r":float(pearsonr(y,p).statistic),
            "mae_pce_pp":float(mean_absolute_error(y,p)),
            "rmse_pce_pp":float(root_mean_squared_error(y,p)),
            "r_squared":float(r2_score(y,p))}

def fit_seed(seed):
    start=time.monotonic()
    a,b=split(seed)
    original_train=e.SET.slice(a)
    original_test=e.SET.slice(b)
    assert np.array_equal(e.DATA.sample_id.iloc[b].to_numpy(),e.DATA.iloc[b].sample_id.to_numpy())
    train=e.Features(original_train.process,original_train.flags,original_train.identities,
                     original_train.doi,original_train.views,Y[a])
    test=e.Features(original_test.process,original_test.flags,original_test.identities,
                    original_test.doi,original_test.views,np.full(len(b),np.nan,dtype=float))
    assert np.isfinite(train.y).all() and np.isnan(test.y).all()
    known_donor=test.identities.Donor.isin(train.identities.Donor).to_numpy()
    known_acceptor=test.identities.Acceptor.isin(train.identities.Acceptor).to_numpy()
    matched_pair=e.process_groups(test,False).Pair.isin(e.process_groups(train,False).Pair).to_numpy()
    same_doi=test.doi.isin(train.doi).to_numpy()
    model_preds={}
    for name in sorted(set(ACTIVE_BLEND)|{"Reference_CDK_ridge"}):
        model_preds[name]=np.asarray(core.predict(train,test,a,b,core.CONFIGS[name]),dtype=float).reshape(-1)
    cdk=model_preds["Reference_CDK_ridge"]
    ensemble=.5*cdk+.5*sum(model_preds[k]*weight for k,weight in ACTIVE_BLEND.items())
    fixed_xgb = e.CONFIGS["reference_XGBoost"]
    assert fixed_xgb["method"]=="direct" and fixed_xgb["view"]=="morgan" and not fixed_xgb["params"]
    xgb=e.predict(train,test,fixed_xgb)

    # Retain the original first-run GBRT preprocessing and parameters.
    features_a=e.old.featurize(e.DATA.iloc[a].reset_index(drop=True))
    features_b=e.old.featurize(e.DATA.iloc[b].reset_index(drop=True))
    flags=["Donor_fp_missing","Acceptor_fp_missing"]
    features_a=features_a.assign(**dict.fromkeys(flags,0))
    features_b=features_b.assign(**dict.fromkeys(flags,0))
    # The original order was process, polymer flags, parse flags, then fingerprint bits.
    ordinary=[column for column in features_a if not column.startswith(("Donor_fp_","Acceptor_fp_"))]
    bits=[column for column in features_a if column.startswith(("Donor_fp_","Acceptor_fp_")) and column not in flags]
    gbrt=base.predict("GBRT",features_a[ordinary+flags+bits],Y[a],features_b[ordinary+flags+bits])
    models={"CDK_role_ridge":cdk,"CDK_selected_ensemble":ensemble,"XGBoost_tuned_Morgan":xgb,
            "GBRT_original_Morgan":gbrt}
    scores=[]
    for name in BASELINES:
        scores.append(dict(seed=seed,model=name,**evaluate_predictions(Y[b],models[name])))
    output=e.DATA.iloc[b][KEYS+[base.LABEL]].reset_index(drop=True)
    output=output.assign(pce_bin=np.asarray(BIN[b],dtype=str),doi_in_train=same_doi,
                         donor_in_train=known_donor,acceptor_in_train=known_acceptor,pair_in_train=matched_pair,**models)
    output.to_csv(OUT/"splits"/f"test_predictions_{seed}.csv",index=False,encoding="utf-8-sig")
    belonging=e.DATA[KEYS].copy()
    belonging["pce_bin"]=np.asarray(BIN,dtype=str)
    belonging["set"]="train"
    belonging.loc[b,"set"]="test"
    belonging.to_csv(OUT/"splits"/f"assignment_{seed}.csv",index=False,encoding="utf-8-sig")
    bins=pd.crosstab(np.asarray(BIN,dtype=str),belonging["set"]).reindex(LABELS).reset_index(names="pce_bin")
    bins.insert(0,"seed",seed)
    aggregate=dict(seed=seed, test_records=len(b),train_records=len(a),
                   train_doi=train.doi.nunique(), test_doi=test.doi.nunique(),
                   shared_doi=len(set(train.doi)&set(test.doi)),
                   test_with_train_doi=int(same_doi.sum()),test_with_train_pair=int(matched_pair.sum()),
                   test_only_donor_unseen=int((~known_donor&known_acceptor).sum()),
                   test_only_acceptor_unseen=int((known_donor&~known_acceptor).sum()),
                   test_both_unseen=int((~known_donor&~known_acceptor).sum()),
                   seconds=round(time.monotonic()-start,1))
    print("Fit",seed,aggregate["seconds"],"r",{x["model"]:round(x["pearson_r"],5) for x in scores},flush=True)
    return scores,bins,aggregate

def main():
    (OUT/"splits").mkdir(exist_ok=True)
    core.prepare_data()
    reference=read_old_results()
    plan=dict(seeds=SEEDS,primary_seed=42,test_fraction=.20,pce_bins=LABELS,
              sample_unit="row",source_hash=e.digest(e.old.SOURCE),fixed_previous_split_hash=PREVIOUS["split_sha256"],
              frozen_config_sha256=sha256((CORE/"selection.json").read_bytes()).hexdigest(),
              original_reference=reference,weights=ACTIVE_BLEND)
    (OUT/"experiment.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    all_scores,all_bins,overlap=[],[],[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        tasks={pool.submit(fit_seed,seed):seed for seed in SEEDS}
        for task in as_completed(tasks):
            try:
                scores,bins,counts=task.result()
            except Exception as exc:
                raise RuntimeError(f"split seed {tasks[task]}") from exc
            all_scores.extend(scores)
            all_bins.append(bins)
            overlap.append(counts)
    metrics=pd.DataFrame(all_scores).sort_values(["seed","model"])
    metrics.to_csv(OUT/"test_scores_by_seed.csv",index=False)
    bin_table=pd.concat(all_bins,ignore_index=True)
    bin_table.to_csv(OUT/"bin_counts.csv",index=False)
    groups=pd.DataFrame(overlap).sort_values("seed")
    groups.to_csv(OUT/"split_overlap.csv",index=False)
    summary=metrics.groupby("model").agg(mean_r=("pearson_r","mean"),sd_r=("pearson_r","std"),
           min_r=("pearson_r","min"),max_r=("pearson_r","max"),mean_mae=("mae_pce_pp","mean"),
           mean_rmse=("rmse_pce_pp","mean"),mean_R2=("r_squared","mean"))
    summary=summary.join(pd.DataFrame(reference).T).sort_values("mean_r",ascending=False)
    summary.to_csv(OUT/"test_scores_summary.csv")
    print("PRIMARY",metrics.loc[metrics.seed.eq(42)].round(6).to_string(index=False),sep="\n",flush=True)
    print("SUMMARY",summary.round(6).to_string(),sep="\n",flush=True)
    print("OVERLAP",groups.to_string(index=False),sep="\n",flush=True)
    print("BINS seed 42",bin_table.loc[bin_table.seed.eq(42)].to_string(index=False),sep="\n",flush=True)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    main()
