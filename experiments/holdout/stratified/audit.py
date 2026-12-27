"""Recompute scores and audit partition membership."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

out=Path(__file__).resolve().parent
plan=json.loads((out/"experiment.json").read_text())
aggregate=pd.read_csv(out/"test_scores_summary.csv")
scores=pd.read_csv(out/"test_scores_by_seed.csv")
overlaps=pd.read_csv(out/"split_overlap.csv")
bins=pd.read_csv(out/"bin_counts.csv")
baseline=pd.read_csv(out.parent/"split_assignments.csv",encoding="utf-8-sig")
assert len(scores)==20 and scores.n.eq(1461).all()
assert sum(baseline.set.eq("train"))==6048 and sum(baseline.set.eq("test"))==1254
assert len(overlaps)==5 and set(overlaps.seed)==set(plan["seeds"])
reference=pd.read_csv(out.parent/"conjugation"/"test_predictions.csv",encoding="utf-8-sig")
ref_y=reference.PCE_max_percent.to_numpy()
assert abs(pearsonr(ref_y,reference.Fixed_average_with_reference).statistic-plan["original_reference"]["CDK_selected_ensemble"]["old_r"])<1e-10
for seed in plan["seeds"]:
    assignment=pd.read_csv(out/"splits"/f"assignment_{seed}.csv",encoding="utf-8-sig")
    predictions=pd.read_csv(out/"splits"/f"test_predictions_{seed}.csv",encoding="utf-8-sig")
    assert len(assignment)==7302 and assignment.sample_id.is_unique
    assert set(assignment.sample_id)==set(baseline.sample_id)
    assert assignment.set.value_counts().to_dict()=={"train":5841,"test":1461}
    assert len(bins.loc[bins.seed.eq(seed)])==len(plan["pce_bins"])
    a,b=[assignment.loc[assignment.set.eq(name)].reset_index(drop=True) for name in ("train","test")]
    assert predictions.sample_id.equals(b.sample_id) and predictions.doi_group.equals(b.doi_group)
    assert predictions.pce_bin.equals(b.pce_bin)
    assert set(a.sample_id).isdisjoint(b.sample_id)
    doi_in=b.doi_group.isin(a.doi_group)
    assert predictions.doi_in_train.equals(doi_in)
    assert int(doi_in.sum())==overlaps.loc[overlaps.seed.eq(seed),"test_with_train_doi"].iloc[0]
    for row in bins[bins.seed.eq(seed)].itertuples():
        assert row.train==int(a.pce_bin.eq(row.pce_bin).sum()) and row.test==int(b.pce_bin.eq(row.pce_bin).sum())
        assert abs(row.test-.2*(row.train+row.test))<1.1
    truth=predictions.PCE_max_percent.to_numpy()
    for row in scores[scores.seed.eq(seed)].itertuples():
        p=predictions[row.model].to_numpy()
        expected=[pearsonr(truth,p).statistic,mean_absolute_error(truth,p),root_mean_squared_error(truth,p),r2_score(truth,p)]
        np.testing.assert_allclose(expected,[row.pearson_r,row.mae_pce_pp,row.rmse_pce_pp,row.r_squared],
                                   rtol=0,atol=1e-10)
    if seed==plan["primary_seed"]:
        a=predictions.PCE_max_percent.to_numpy()
        g=predictions.CDK_selected_ensemble.to_numpy()
        measures={}
        for label, mask in (
          ("DOI_seen_in_train",predictions.doi_in_train),
          ("DOI_unseen_in_train",~predictions.doi_in_train),
          ("pair_seen_in_train",predictions.pair_in_train),
          ("pair_unseen_in_train",~predictions.pair_in_train)):
            sized=int(mask.sum())
            value=None if sized<3 or np.ptp(a[mask])==0 else float(pearsonr(a[mask],g[mask]).statistic)
            measures[label]={"n":sized,"r":value,"mae":float(mean_absolute_error(a[mask],g[mask]))}
        (out/"primary_overlap_diagnostic.json").write_text(json.dumps(measures,indent=2),encoding="utf-8")
        print("Primary subgroup diagnostics",measures)
assert np.allclose(aggregate.set_index("model").mean_r,scores.groupby("model").pearson_r.mean().reindex(aggregate.model))
print("VERIFIED",len(scores),"test scores;",len(plan["seeds"]),"seeds; original",len(baseline),"sample IDs")
