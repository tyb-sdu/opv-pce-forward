"""Verify paired scores and subgroup counts against frozen test IDs."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

root = Path(__file__).resolve().parent
hold = root.parent
membership = pd.read_csv(hold/"split_assignments.csv",encoding="utf-8-sig")
train = membership[membership["set"].eq("train")]
test = membership[membership["set"].eq("test")].reset_index(drop=True)
prior = pd.read_csv(hold/"multiview"/"test_predictions.csv",encoding="utf-8-sig")
assert (len(train),len(test),test.doi_group.nunique())==(6048,1254,136)
assert set(train.doi_group).isdisjoint(test.doi_group)
assert test.sample_id.equals(prior.sample_id) and test.doi_group.equals(prior.doi_group)
y = prior.PCE_max_percent.to_numpy()
base = prior.New_and_prior_blend.to_numpy()
groups, doi = pd.factorize(prior.doi_group)
rng = np.random.default_rng(42)
weights = rng.multinomial(len(doi),np.full(len(doi),1/len(doi)),size=5000)

def resample(p):
    terms = (np.ones(len(y)),y,p,y*y,p*p,y*p)
    totals = np.column_stack([np.bincount(groups,weights=v,minlength=len(doi)) for v in terms])
    n,sx,sy,sxx,syy,sxy=(weights@totals).T
    return (n*sxy-sx*sy)/np.sqrt((n*sxx-sx*sx)*(n*syy-sy*sy))

ref = resample(base)
total = 0
output = []
for folder, expected_count in [(root,20),(root/"unfolded",13)]:
    plan = json.loads((folder/"selection.json").read_text())
    assert plan["split_sha256"] == hashlib.sha256((hold/"split_assignments.csv").read_bytes()).hexdigest()
    prediction = pd.read_csv(folder/"test_predictions.csv", encoding="utf-8-sig")
    score = pd.read_csv(folder/"test_scores.csv")
    assert len(score) == expected_count and score.n.eq(1254).all()
    assert prediction.sample_id.equals(test.sample_id) and prediction.doi_group.equals(test.doi_group)
    assert prediction.sample_id.is_unique
    np.testing.assert_allclose(prediction.PCE_max_percent,y,rtol=0,atol=1e-12)
    np.testing.assert_allclose(prediction.Previous_best,base,rtol=0,atol=1e-12)
    for row in score.itertuples():
        pred = prediction[row.model].to_numpy()
        expected = [pearsonr(y,pred).statistic,mean_absolute_error(y,pred),
                    root_mean_squared_error(y,pred),r2_score(y,pred)]
        np.testing.assert_allclose([row.pearson_r,row.mae_pce_pp,row.rmse_pce_pp,row.r_squared],
                                   expected,rtol=0,atol=1e-10)
        lo,hi = np.quantile(resample(pred)-ref,[.025,.975])
        output.append({"experiment":folder.name,"model":row.model, "r":row.pearson_r,
                       "MAE":row.mae_pce_pp,"RMSE":row.rmse_pce_pp,"R2":row.r_squared,
                       "delta_r":row.pearson_r-pearsonr(y,base).statistic,
                       "delta_low":lo,"delta_high":hi})
    total += len(score)
    print("Validation choice",folder.name,plan.get("best_internal",plan["selected"]),flush=True)
verified = pd.DataFrame(output).sort_values("r",ascending=False)
verified.to_csv(root/"verified_test_comparisons.csv",index=False)
print(verified.round(6).to_string(index=False),flush=True)
print("VERIFIED",total,"score rows,",len(test),"fixed test rows,",len(doi),"DOIs",flush=True)
