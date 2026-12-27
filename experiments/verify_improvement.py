from pathlib import Path
from statistics import correlation, mean
import csv
import json
import math

path=Path("extensions")
original=Path("results")
def load(directory,name):
    with (directory/name).open(newline="") as stream:
        return list(csv.DictReader(stream))
series={
    "historical_oof": load(path,"predictions_historical_oof.csv"),
    "historical_2024": load(path,"predictions_historical_2024.csv"),
    "recent_holdout_repeat": load(path,"predictions_recent_repeat.csv"),
}
splits=list(series)
assert [len(series[k]) for k in splits]==[6265,918,1037]
assert {int(r["Year"]) for r in series["historical_2024"]}=={2024}
old_dois={r["doi_group"] for r in series["historical_oof"]}
new_dois={r["doi_group"] for r in series["recent_holdout_repeat"]}
assert not old_dois & new_dois and [len(old_dois),len(new_dois)]==[531,145]
old_labels={r["source_row"]:(r["PCE_max_percent"],r["doi_group"]) for r in series["historical_oof"]}
assert all(old_labels[r["source_row"]]==(r["PCE_max_percent"],r["doi_group"]) for r in series["historical_2024"])
previous=load(original,"predictions_historical_oof.csv")
assert all((row["fold"],row["source_row"],row["doi_group"])==(prior["fold"],prior["source_row"],prior["doi_group"])
           for row,prior in zip(series["historical_oof"],previous))
prior_recent=load(original,"predictions_recent_holdout.csv")
assert all((row["source_row"],float(row["PCE_max_percent"]),row["doi_group"])==(prior["source_row"],float(prior["PCE_max_percent"]),prior["doi_group"])
           for row,prior in zip(series["recent_holdout_repeat"],prior_recent))
rows=load(path,"scores.csv")
scores={}
for row in rows:
    name=row["model"]
    subset=row["split"]
    table=series[subset]
    ys=[float(r["PCE_max_percent"]) for r in table]
    ps=[float(r[name]) for r in table]
    r=correlation(ys,ps)
    mae=mean(abs(a-b) for a,b in zip(ys,ps))
    rmse=math.sqrt(mean((a-b)**2 for a,b in zip(ys,ps)))
    for metric,actual in [("pearson_r",r),("mae_pce_pp",mae),("rmse_pce_pp",rmse)]:
        assert math.isclose(float(row[metric]),actual,rel_tol=1e-9,abs_tol=1e-9),(name,subset,metric,row[metric],actual)
    scores.setdefault(name,{})[subset]=[r,mae,rmse]
original_scores={(r["model"],r["split"]):r for r in load(original,"scores.csv") if r["features"]=="process_and_molecule"}
for model in ("CatBoost","XGBoost"):
    for here,before in [("historical_oof","historical_oof"),("recent_holdout_repeat","recent_holdout")]:
        orig=float(original_scores[(model,before)]["pearson_r"])
        assert math.isclose(orig,scores["Base_"+model][here][0],rel_tol=1e-9)
comparison=load(path,"paired_comparisons.csv")
ranked=sorted(scores,key=lambda model:scores[model]["historical_oof"][0],reverse=True)
best={split:max(scores,key=lambda n:scores[n][split][0]) for split in splits}
material=load(path,"recent_by_material.csv")
focus=set(best.values())|{"Base_CatBoost","Base_XGBoost"}
cohorts=[{key:row[key] for key in ("model","material_exposure","n","pearson_r","mae_pce_pp")} for row in material if row["model"] in focus]
paired={row["model"]:{k:float(row[k]) for k in ("delta_r","low95","high95")} for row in comparison if row["split"]=="recent_holdout_repeat"}
print("VERIFIED LABELS, FROZEN FOLDS, BASELINES, AND METRICS")
print("ORDER OF METRICS","r, MAE, RMSE")
print("ORDER OF SPLITS",json.dumps(splits))
print("SUMMARY",json.dumps([[name,[scores[name][s] for s in splits],paired[name]] for name in ranked]))
print("WINNERS",json.dumps(best))
print("COHORTS",json.dumps(cohorts))
