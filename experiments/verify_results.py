from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import correlation, mean

root=Path("results")
meta=json.loads((root/"run_metadata.json").read_text())
def records(name):
    with (root/name).open(newline="") as stream:
        return list(csv.DictReader(stream))
old=records("predictions_historical_oof.csv")
new=records("predictions_recent_holdout.csv")
assert len(old)==meta["historical"]["n"]==6265
assert len(new)==meta["recent"]["n"]==1037
old_doi=defaultdict(set)
for row in old: old_doi[row["doi_group"]].add(row["fold"])
new_doi={row["doi_group"] for row in new}
assert len(old_doi)==531 and len(new_doi)==145
assert not old_doi.keys() & new_doi
assert all(len(s)==1 for s in old_doi.values()) and {row["fold"] for row in old}==set("12345")
assert len({int(row["source_row"]) for row in old})==len(old)
assert len({int(row["source_row"]) for row in new})==len(new)
scores=records("scores.csv")
assert len(scores)==16
def verify(score, table):
    name=score["model"]
    feature=score["features"]
    column=feature+"__"+name
    y=[float(row["PCE_max_percent"]) for row in table]
    p=[float(row[column]) for row in table]
    if name=="XGBoost" and table is new:
        import numpy as np
        p=np.asarray(p,dtype=np.float32).astype(np.float64).tolist()
    assert all(math.isfinite(v) for v in p)
    assert int(score["n"])==len(y)
    err=[b-a for a,b in zip(y,p)]
    exact={"mae_pce_pp":mean(abs(v) for v in err),"rmse_pce_pp":math.sqrt(mean(v*v for v in err)),"bias_pce_pp":mean(err)}
    if name!="Median" and len(set(p))>1:
        exact["pearson_r"]=correlation(y,p)
    for key,value in exact.items():
        assert math.isclose(float(score[key]),value,rel_tol=1e-9,abs_tol=1e-9),(column,key,score[key],value)
for score in scores:
    table=old if score["split"]=="historical_oof" else new
    verify(score,table)

from openpyxl import load_workbook
for filename, pred in [("historical.xlsx", old), ("recent.xlsx", new)]:
    with_source = load_workbook(Path("data")/filename,read_only=True,data_only=True)
    try:
        rows=with_source.active.iter_rows(values_only=True)
        header=next(rows)
        label_index=header.index("PCE_max_percent")
        labels = {}
        for i, row in enumerate(rows, start=2):
            try:
                value = float(row[label_index])
            except (ValueError, TypeError):
                continue
            if math.isfinite(value):
                labels[i] = value
        assert len(labels)==len(pred)
        assert all(math.isclose(labels[int(row["source_row"])],float(row["PCE_max_percent"]),rel_tol=1e-12) for row in pred)
    finally:
        with_source.close()
print("VERIFIED SOURCE LABELS, PREDICTIONS, DOI SPLITS AND METRICS")
print("METADATA",json.dumps(meta,ensure_ascii=False))
def tight(rows, columns):
    return [[row[column] for column in columns] for row in rows]
main_cols=["model","features","split","n","pearson_r","fold_r_sd","pearson_lo95","pearson_hi95","mae_pce_pp","rmse_pce_pp","r_squared","bias_pce_pp"]
print("SCORE COLUMNS",", ".join(main_cols))
print("SCORES",json.dumps(tight(scores,main_cols)))
cohorts=records("holdout_by_material.csv")
subset_cols=["model","material_exposure","n","doi_count","pearson_r","mae_pce_pp","bias_pce_pp"]
print("MATERIAL COLUMNS",", ".join(subset_cols))
print("MATERIAL",json.dumps(tight([r for r in cohorts if r["features"]=="process_and_molecule"],subset_cols)))

import numpy as np
import pandas as pd
target=np.array([float(row["PCE_max_percent"]) for row in new])
dois=np.array([row["doi_group"] for row in new])
best_cv=meta["best_model_by_historical_oof_r"]
best_holdout=max([
    row for row in scores if row["features"]=="process_and_molecule" and row["split"]=="recent_holdout" and row["pearson_r"]
], key=lambda row: float(row["pearson_r"]))["model"]

def sampled_corr(column, batches):
    pred=np.array([float(row[column]) for row in new],dtype=np.float32 if column.endswith("__XGBoost") else np.float64).astype(np.float64)
    material=np.column_stack((np.ones(len(target)),target,pred,target**2,pred**2,target*pred))
    moments=pd.DataFrame(material).groupby(dois).sum().to_numpy()
    n,y,p,yy,pp,yp=moments[batches].sum(axis=1).T
    return (n*yp-y*p)/np.sqrt((n*yy-y*y)*(n*pp-p*p))

which=np.random.default_rng(42).integers(len(new_doi),size=(1200,len(new_doi)))
selected=sampled_corr("process_and_molecule__"+best_cv,which)
subtracted=sampled_corr("molecule_only__"+best_cv,which)
comparison={
    "cv_model": best_cv, "highest_holdout_model": best_holdout,
    "added_process_delta_r_interval": np.quantile(selected-subtracted,[0.025,0.975]).tolist(),
}
if best_cv!=best_holdout:
    winner=sampled_corr("process_and_molecule__"+best_holdout,which)
    comparison["top_test_minus_cv_best_delta_r_interval"]=np.quantile(winner-selected,[0.025,0.975]).tolist()
print("PAIRED BOOTSTRAP",json.dumps(comparison))
