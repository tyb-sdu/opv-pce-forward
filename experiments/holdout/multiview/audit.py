from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score
import json
from hashlib import sha256

p=Path(".")
plan=json.loads((p/"selection.json").read_text())
pred=pd.read_csv(p/"test_predictions.csv",encoding="utf-8-sig")
scores=pd.read_csv(p/"test_scores.csv")
assigned=pd.read_csv(p/"../split_assignments.csv",encoding="utf-8-sig")
holdout=assigned[assigned["set"]=="test"].reset_index(drop=True)
assert plan["split_digest"]==sha256((p/"../split_assignments.csv").read_bytes()).hexdigest()
assert holdout.sample_id.equals(pred.sample_id) and holdout.doi_group.equals(pred.doi_group)
assert set(assigned[assigned["set"]=="train"].doi_group).isdisjoint(pred.doi_group)
assert len(pred)==1254 and pred.doi_group.nunique()==136
assert assigned["source_workbook"].nunique()==2
assert scores.n.eq(1254).all()
y=pred["PCE_max_percent"].to_numpy()
for row in scores.itertuples():
    x=pred[row.model].to_numpy()
    actual=[pearsonr(y,x).statistic,mean_absolute_error(y,x),root_mean_squared_error(y,x),r2_score(y,x)]
    np.testing.assert_allclose(actual,[row.pearson_r,row.mae_pce_pp,row.rmse_pce_pp,row.r_squared],rtol=0,atol=1e-10)
for name in plan["shortlist"]:
    np.testing.assert_allclose(np.load(p/"final"/f"{name}.npy"),pred[name],rtol=0,atol=1e-12)
assert len(pred.sample_id.unique())==1254
interval=pd.read_csv(p/"test_intervals.csv").set_index("model")
print(scores.sort_values("pearson_r",ascending=False).to_string(index=False))
print("BEST TEST INTERVALS")
print(interval.reindex(scores.nlargest(4,"pearson_r").model).to_string())
print("PREDECLARED TOP SINGLE",plan["top_single"])
print("GLOBAL WEIGHTS",{n: round(w,4) for n,w in plan["global"].items() if w>.01})
print("CONFIGS",len(plan["candidate_settings"]))
print("METHOD",plan["candidate_settings"][scores.nlargest(1,"pearson_r").model.iloc[0]] if scores.nlargest(1,"pearson_r").model.iloc[0] in plan["candidate_settings"] else "blend")
print("COVERAGE")
print(pred.coverage.value_counts().to_string())
print("VERIFIED",len(scores),"rows");
