from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
hold = HERE.parent
info = json.loads((HERE/"experiment.json").read_text())
assert hashlib.sha256((hold/"split_assignments.csv").read_bytes()).hexdigest() == info["original_split_sha256"]
ids = pd.read_csv(hold/"split_assignments.csv",encoding="utf-8-sig")
train = ids[ids["set"]=="train"].reset_index(drop=True)
test = ids[ids["set"]=="test"].reset_index(drop=True)
selection = pd.read_csv(HERE/"development_split.csv",encoding="utf-8-sig")
predictions = pd.read_csv(HERE/"test_predictions.csv",encoding="utf-8-sig")
assert selection.sample_id.equals(train.sample_id)
assert selection.groupby("doi_group").subset.nunique().eq(1).all()
assert predictions.sample_id.equals(test.sample_id)
assert predictions.doi_group.equals(test.doi_group)
assert set(train.doi_group).isdisjoint(test.doi_group)
assert train.sample_id.is_unique and test.sample_id.is_unique and set(train.sample_id).isdisjoint(test.sample_id)
assert (len(train),len(test),test.doi_group.nunique())==(6048,1254,136)
assert len(ids)==7302 and len(ids["source_workbook"].unique())==2

y=predictions["PCE_max_percent"].to_numpy()
ranking=pd.read_csv(HERE/"test_scores.csv").set_index("model")
assert set(ranking.index)==set(info["configuration_grid"]) | {"Ridge","GBRT"}
assert len(ranking)==12
settings={}
for name,row in ranking.iterrows():
    pred=predictions[name].to_numpy()
    recorded=[row.pearson_r,row.mae_pce_pp,row.rmse_pce_pp,row.r_squared]
    audited=[pearsonr(y,pred).statistic,mean_absolute_error(y,pred),root_mean_squared_error(y,pred),r2_score(y,pred)]
    np.testing.assert_allclose(recorded,audited,rtol=0,atol=1e-10)
    if name in info["configuration_grid"]:
        log=json.loads((HERE/f"{name}.json").read_text())
        if log["validation"]:
            assert len(log["validation"])==len(info["configuration_grid"][name])
            best=max(log["validation"],key=lambda record:(record["pearson_r"],-record["mae_pce_pp"]))
            assert best["parameters"]==log["selected"]
        settings[name]=log["selected"]
        if log["warnings"]:
            print("WARNING",name,log["warnings"][:2])
    print(f"{name:15s} {row.pearson_r:.6f} {row.mae_pce_pp:.5f} {row.rmse_pce_pp:.5f} {row.r_squared:.6f}")

doi_idx,doi_names=pd.factorize(predictions.doi_group)
rng=np.random.default_rng(42)
num_draws=5000
num_groups=len(doi_names)
weights=rng.multinomial(num_groups,np.full(num_groups,1/num_groups),size=num_draws)
def aggregate(values):
    return np.bincount(doi_idx,weights=values,minlength=num_groups)
def grouped_r(fitted):
    sums = np.column_stack([aggregate(t) for t in [np.ones(len(y)),y,fitted,y**2,fitted**2,y*fitted]])
    n,sx,sy,sxx,syy,sxy=(weights@sums).T
    return (n*sxy-sx*sy)/np.sqrt((n*sxx-sx**2)*(n*syy-sy**2))
reference=grouped_r(predictions["GBRT"].to_numpy())
intervals={}
for name in ranking.index:
    different=grouped_r(predictions[name].to_numpy()) - reference
    intervals[name]=np.quantile(different,[0.025,0.975]).tolist()
best=ranking.pearson_r.idxmax()
lowest=ranking.mae_pce_pp.idxmin()
print("best_r",best,"min_MAE",lowest)
print("delta_r",ranking.loc[best,"pearson_r"]-ranking.loc["GBRT","pearson_r"])
print("delta_interval",intervals[best])
print("best params",settings.get(best))
print("lowest MAE params",settings.get(lowest))
print("selected",len(settings),"independent score checks",len(ranking))
(HERE/"verification.json").write_text(json.dumps({
    "train_count":len(train),"test_count":len(test), "testing_groups":num_groups,
    "selected_parameters":settings, "test_metrics_checked":len(ranking),
    "doi_paired_bootstrap_draws":num_draws,"delta_r_vs_GBRT_intervals_95":intervals,
    "note":"Descriptive percentile intervals conditional on the fitted models, unadjusted for model selection."
},indent=2))
