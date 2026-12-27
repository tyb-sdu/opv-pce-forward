"""Verify test metrics, exact split membership, and transfer to unobserved molecules."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score

root=Path(__file__).resolve().parent
hold=root.parent
models=pd.read_csv(root/"test_scores.csv")
pred=pd.read_csv(root/"test_predictions.csv",encoding="utf-8-sig")
reference=pd.read_csv(hold/"roles"/"test_predictions.csv",encoding="utf-8-sig")
split=pd.read_csv(hold/"split_assignments.csv",encoding="utf-8-sig")
train=split[split["set"].eq("train")]
test=split[split["set"].eq("test")].reset_index(drop=True)
assert (len(train),len(test),test.doi_group.nunique())==(6048,1254,136)
assert set(train.doi_group).isdisjoint(test.doi_group)
assert pred.sample_id.is_unique and pred.sample_id.equals(test.sample_id) and pred.doi_group.equals(test.doi_group)
assert reference.sample_id.equals(test.sample_id)
assert models.n.eq(1254).all()
y=reference.PCE_max_percent.to_numpy()
np.testing.assert_allclose(pred.PCE_max_percent,y,atol=1e-12,rtol=0)
np.testing.assert_allclose(pred.Reference_CDK_ridge,reference.cdk_additive,atol=1e-10,rtol=0)
choice=json.loads((root/"selection.json").read_text())
validation=pd.read_csv(root/"validation_scores.csv")
assert choice["split_sha256"]==sha256((hold/"split_assignments.csv").read_bytes()).hexdigest()
assert len(choice["configurations"])==len(validation)
assert choice["main"]==validation.model.iloc[0]
assert set(choice["test_models"])|{"Training_selected_ensemble","Fixed_average_with_reference"}==set(models.model)
assert len(list(root.joinpath("predictions").glob("*.0.npy")))==len(validation)
group_idx,doi=pd.factorize(pred.doi_group)
n=len(doi)
weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
def resample(values):
    terms=(np.ones_like(y),y,values,y*y,values*values,y*values)
    agg=np.column_stack([np.bincount(group_idx,weights=x,minlength=n) for x in terms])
    count,sx,sy,qx,qy,xy=(weights@agg).T
    return (count*xy-sx*sy)/np.sqrt((count*qx-sx*sx)*(count*qy-sy*sy))
baseline=resample(pred.Reference_CDK_ridge.to_numpy())
verified=[]
for row in models.itertuples():
    p=pred[row.model].to_numpy()
    measured=[pearsonr(y,p).statistic,mean_absolute_error(y,p),root_mean_squared_error(y,p),r2_score(y,p)]
    np.testing.assert_allclose(measured,[row.pearson_r,row.mae_pce_pp,row.rmse_pce_pp,row.r_squared],atol=1e-10,rtol=0)
    low,high=np.quantile(resample(p)-baseline,[.025,.975])
    verified.append({"model":row.model,"pearson_r":measured[0],"mae":measured[1],
                     "rmse":measured[2],"r_squared":measured[3],"delta_low":low,"delta_high":high})
data=pd.DataFrame(verified)
data.to_csv(root/"verified_scores.csv",index=False)
print(data.round(6).to_string(index=False))
print("Validated",len(validation),"configurations and",len(data),"test rows of metrics.")
print("Train-selected individual model",choice["main"])
