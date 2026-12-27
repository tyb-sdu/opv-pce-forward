"""Audit saved CDK and Morgan predictions against identical test memberships."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

root=Path.cwd()
hold=root.parent
plan=json.loads(Path("plan.json").read_text())
metrics=pd.read_csv("paired_scores.csv")
by_pair=pd.read_csv("pair_subgroup_by_seed.csv")
old_metrics=pd.read_csv(hold/"stratified_extended"/"test_scores_by_seed.csv")
summary=pd.read_csv("paired_summary.csv")
assert len(metrics)==70 and metrics.n.eq(1461).all()
assert len(summary)==7 and len(by_pair)==80
for seed in plan["seeds"]:
    source=hold/"stratified"/"splits"/f"assignment_{seed}.csv"
    assert sha256(source.read_bytes()).hexdigest()==plan["original_split_hashes"][str(seed)]
    parts=pd.read_csv(source,encoding="utf-8-sig")
    assert parts.sample_id.is_unique and parts["set"].value_counts().to_dict()=={"train":5841,"test":1461}
    test=parts[parts["set"].eq("test")].reset_index(drop=True)
    train=parts[parts["set"].eq("train")]
    ref=pd.read_csv(hold/"stratified_extended"/f"test_predictions_{seed}.csv",encoding="utf-8-sig")
    p=pd.read_csv(f"paired_predictions_{seed}.csv",encoding="utf-8-sig")
    assert test.sample_id.equals(p.sample_id) and ref.sample_id.equals(p.sample_id)
    assert test.doi_group.equals(p.doi_group)
    assert set(train.sample_id).isdisjoint(p.sample_id)
    assert p.train_DOI.equals(ref.train_DOI) and p.train_pair.equals(ref.train_pair)
    np.testing.assert_allclose(p.PCE_max_percent,ref.PCE_max_percent,rtol=0,atol=1e-12)
    y=p.PCE_max_percent.to_numpy()
    for row in metrics[metrics.seed.eq(seed)].itertuples():
        values=p[f"{row.model}_{row.fingerprint}"].to_numpy()
        scale=[pearsonr(y,values).statistic,mean_absolute_error(y,values),
               root_mean_squared_error(y,values),r2_score(y,values)]
        np.testing.assert_allclose(scale,[row.pearson_r,row.mae_pce_pp,row.rmse_pce_pp,row.r_squared],rtol=0,atol=1e-10)
        if row.fingerprint=="CDK":
            old_name=plan["models"][row.model][0]
            q=old_metrics[old_metrics.seed.eq(seed)&old_metrics.model.eq(old_name)]
            assert len(q)==1
            np.testing.assert_allclose(q.pearson_r.iloc[0],row.pearson_r,rtol=0,atol=1e-10)
            np.testing.assert_allclose(ref[old_name],values,rtol=0,atol=1e-12)
    for row in by_pair[by_pair.seed.eq(seed)].itertuples():
        mask=p.train_pair.eq(row.group=="seen pair")
        assert mask.sum()==row.n
        np.testing.assert_allclose(
            pearsonr(y[mask],p.loc[mask,f"{row.model}_{row.fingerprint}"]).statistic,row.pearson_r,rtol=0,atol=1e-10)
    if seed==42:
        clusters,names=pd.factorize(p.doi_group)
        n=len(names)
        weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
        def boot(values):
            terms=(np.ones(len(y)),y,values,y*y,values*values,y*values)
            pieces=np.column_stack([np.bincount(clusters,weights=w,minlength=n) for w in terms])
            count,sx,sy,qx,qy,xy=(weights@pieces).T
            return (count*xy-sx*sy)/np.sqrt((count*qx-sx*sx)*(count*qy-sy*sy))
        findings=[]
        for name in plan["models"]:
            a,b=[p[f"{name}_{f}"].to_numpy() for f in ("Morgan","CDK")]
            lower,upper=np.quantile(boot(a)-boot(b),[.025,.975])
            findings.append(dict(model=name,cluster_seed=42,n=n,delta=pearsonr(y,a).statistic-pearsonr(y,b).statistic,
                                 delta_low=lower,delta_high=upper))
        pd.DataFrame(findings).to_csv("primary_bootstrap_intervals.csv",index=False)
        print(pd.DataFrame(findings).round(6).to_string(index=False))
original=pd.read_csv(hold/"split_assignments.csv",encoding="utf-8-sig")
original=original.loc[original["set"].eq("test")].reset_index(drop=True)
p=pd.read_csv("extra_trees_doi_predictions.csv",encoding="utf-8-sig")
assert original.sample_id.equals(p.sample_id) and len(p)==1254
for row in pd.read_csv("extra_trees_doi_reference.csv").itertuples():
    np.testing.assert_allclose(pearsonr(p.PCE,p[row.fingerprint]).statistic,row.pearson_r,rtol=0,atol=1e-10)
print("VERIFIED",len(metrics),"matched scores",len(by_pair),"subgroups and 2 DOI results",flush=True)
