from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

root=Path(__file__).resolve().parent
hold=root.parent
prior=pd.read_csv(hold/"roles"/"test_predictions.csv",encoding="utf-8-sig")
membership=pd.read_csv(hold/"split_assignments.csv",encoding="utf-8-sig")
test=membership.loc[membership["set"].eq("test")].reset_index(drop=True)
train=membership.loc[membership["set"].eq("train")]
assert len(test)==1254 and len(train)==6048
assert test.sample_id.equals(prior.sample_id) and test.doi_group.equals(prior.doi_group)
assert test.sample_id.is_unique and set(test.doi_group).isdisjoint(train.doi_group)
y=prior.PCE_max_percent.to_numpy()
reference=prior.cdk_additive.to_numpy()
codes,doi=pd.factorize(test.doi_group)
rng=np.random.default_rng(42)
weights=rng.multinomial(len(doi),np.full(len(doi),1/len(doi)),size=5000)

def boot(values):
    cols=(np.ones_like(y),y,values,y*y,values*values,y*values)
    aggs=np.column_stack([np.bincount(codes,weights=x,minlength=len(doi)) for x in cols])
    n,sx,sy,qx,qy,xy=(weights@aggs).T
    return (n*xy-sx*sy)/np.sqrt((n*qx-sx*sx)*(n*qy-sy*sy))

baseline=boot(reference)
out=[]
for folder, count, label in [(root/"process_contrasts",19,"contrast"),(root,6,"graph")]:
    metrics=pd.read_csv(folder/"test_scores.csv")
    values=pd.read_csv(folder/"test_predictions.csv",encoding="utf-8-sig")
    assert len(metrics)==count and metrics.n.eq(1254).all()
    assert values.sample_id.equals(test.sample_id) and values.doi_group.equals(test.doi_group)
    np.testing.assert_allclose(y,values.PCE_max_percent,atol=1e-12,rtol=0)
    if label=="graph":
        np.testing.assert_allclose(values.CDK_reference,reference,rtol=0,atol=1e-12)
    for row in metrics.itertuples():
        pred=values[row.model].to_numpy()
        scores=[pearsonr(y,pred).statistic,mean_absolute_error(y,pred),root_mean_squared_error(y,pred),r2_score(y,pred)]
        names=("pearson_r","mae_pce_pp","rmse_pce_pp","r_squared") if label=="graph" else ("pearson_r","mae","rmse","r_squared")
        np.testing.assert_allclose(scores,[getattr(row,k) for k in names],rtol=0,atol=1e-10)
        bounds=np.quantile(boot(pred)-baseline,[.025,.975])
        out.append({"experiment":label,"model":row.model,"r":scores[0],"mae":scores[1],"rmse":scores[2],
                    "r_squared":scores[3],"delta_low":bounds[0],"delta_high":bounds[1]})
report=pd.DataFrame(out).sort_values("r",ascending=False)
report.to_csv(root/"audited_scores.csv",index=False)
for key in ("contrast","graph"):
    print(report[report.experiment.eq(key)].head(6).round(6).to_string(index=False))
print("Verified",len(report),"results and",len(test),"test predictions per model. DOI count",len(doi))
