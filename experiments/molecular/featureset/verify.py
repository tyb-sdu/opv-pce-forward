"""Audit row identity and paired differences with clusters defined by test paper."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
split=pd.read_csv(root.parent/"split_assignments.csv")
pred=pd.read_csv(root/"test_predictions.csv")
metrics=pd.read_csv(root/"test_scores.csv")
plan=json.loads((root/"evaluation_plan.json").read_text())
ref=pd.read_csv(root.parent/"test_predictions.csv")
assert len(metrics)==len(plan["evaluation"])==18
assert len(pred)==1461 and pred.sample_id.is_unique
assert pred.sample_id.equals(split.loc[split["set"].eq("test"),"sample_id"].reset_index(drop=True))
assert pred.sample_id.equals(ref.sample_id)
assert pred.doi_group.equals(ref.doi_group)
assert not set(pred.sample_id).intersection(split.loc[split["set"].eq("train"),"sample_id"])
y=pred.PCE_max_percent.to_numpy()
assert np.allclose(y,ref.PCE_max_percent,atol=1e-12,rtol=0)
for item in metrics.itertuples():
    v=pred[item.model].to_numpy()
    assert np.isfinite(v).all()
    np.testing.assert_allclose([np.corrcoef(v,y)[0,1],np.abs(y-v).mean()],[item.r,item.mae],
                               atol=1e-12,rtol=0)
for mol in ("Morgan","Chemprop"):
    np.testing.assert_allclose(pred[mol+"_base_none"],ref[mol+"_ExtraTrees"],rtol=0,atol=1e-11)
print("All rows and metrics verified",len(pred),len(metrics),"unique_DOI",pred.doi_group.nunique())
print(metrics[["model","r","mae","selected"]].round(7).to_string(index=False))
groups=pred.doi_group.factorize()[0]
m=groups.max()+1
rng=np.random.default_rng(410)
weights=rng.multinomial(m,np.full(m,1/m),size=5000)
def cluster_sum(v):
    return weights@np.bincount(groups,weights=v,minlength=m)
n=cluster_sum(np.ones(len(pred)))
sy=cluster_sum(y)
var_y=cluster_sum(y*y)-sy*sy/n
def resampled(name):
    p=pred[name].to_numpy()
    sp=cluster_sum(p)
    var_p=cluster_sum(p*p)-sp*sp/n
    r=(cluster_sum(y*p)-sy*sp/n)/np.sqrt(var_y*var_p)
    return np.column_stack([r,cluster_sum(np.abs(y-p))/n])
def make_label(spec):
    mol,group,removed=spec
    return f"{mol}_{group or 'base'}_{removed}"
winner=make_label(plan["winner"])
with_rms=make_label(plan["separate_morphology_arm"])
comparisons=[
    (winner,"Morgan_base_none"),
    ("Morgan_QMLACV_none","Morgan_base_none"),
    ("Chemprop_QMLACV_none","Chemprop_base_none"),
    ("Joint_QMLACV_none","Joint_base_none"),
    ("Morgan_QMLACV_spin","Morgan_QMLACV_none"),
    ("Chemprop22_QMLACV_none","Chemprop_QMLACV_none"),
    (with_rms,"Morgan_QMLACV_none"),
]
results=[]
for name,base in comparisons:
    diff=resampled(name)-resampled(base)
    lo,hi=np.quantile(diff,[.025,.975],axis=0)
    results.append(dict(model=name,control=base,r_lower=lo[0],r_upper=hi[0],
                        mae_lower=lo[1],mae_upper=hi[1]))
report=pd.DataFrame(results)
report.to_csv(root/"paired_doi_bootstrap.csv",index=False)
print(report.round(6).to_string(index=False))
print("Ablation")
a=pd.read_csv(root/"anchors.csv",keep_default_na=False)
print(a.loc[(a.molecule=="Morgan")&(a.added=="QMLACV"),["dropped","r","mae"]].round(6).to_string(index=False))
print("All prespecified tests passed.")
