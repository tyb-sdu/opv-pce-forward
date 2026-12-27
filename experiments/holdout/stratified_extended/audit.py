from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

root=Path.cwd()
hold=root.parent
plan=json.loads(Path("plan.json").read_text())
former=hold/"stratified"
scores=pd.read_csv("test_scores_by_seed.csv")
nested=pd.read_csv("train_only_scores_by_seed.csv")
row_effect=pd.read_csv("control_scores_by_seed.csv")
direct=pd.read_csv("same_test_control_scores.csv")
assert (len(scores),len(nested),len(row_effect),len(direct))==(55,20,16,7)
assert scores.n.eq(1461).all() and nested.n.eq(1461).all() and direct.n.eq(1461).all()

def check(score,actual,guess):
    assert len(actual)==score.n and np.isfinite(guess).all()
    np.testing.assert_allclose(
        [score.pearson_r,score.mae_pce_pp,score.rmse_pce_pp,score.r_squared],
        [pearsonr(actual,guess).statistic,mean_absolute_error(actual,guess),
         root_mean_squared_error(actual,guess),r2_score(actual,guess)],rtol=0,atol=1e-10)

for seed in plan["seeds"]:
    previous_path=former/"splits"/f"assignment_{seed}.csv"
    assert hashlib.sha256(previous_path.read_bytes()).hexdigest()==plan["assignment_hashes"][str(seed)]
    membership=pd.read_csv(previous_path,encoding="utf-8-sig")
    assert len(membership)==7302 and membership.sample_id.is_unique
    assert membership["set"].value_counts().to_dict()=={"train":5841,"test":1461}
    expect=membership[membership["set"].eq("test")].reset_index(drop=True)
    tr=membership[membership["set"].eq("train")]
    for protocol,data in (("",scores),("train_only_",nested)):
        p=pd.read_csv(f"{protocol}test_predictions_{seed}.csv",encoding="utf-8-sig")
        assert expect.sample_id.equals(p.sample_id) and expect.doi_group.equals(p.doi_group)
        assert set(tr.sample_id).isdisjoint(p.sample_id)
        y=p.PCE_max_percent.to_numpy()
        for row in data.loc[data.seed.eq(seed)].itertuples():
            check(row,y,p[row.model].to_numpy())
    prior=pd.read_csv(former/"splits"/f"test_predictions_{seed}.csv",encoding="utf-8-sig")
    p=pd.read_csv(f"test_predictions_{seed}.csv",encoding="utf-8-sig")
    assert p.sample_id.equals(prior.sample_id)
    for name in ["CDK_role_ridge","CDK_selected_ensemble","GBRT_original_Morgan","XGBoost_tuned_Morgan"]:
        np.testing.assert_allclose(p[name],prior[name],rtol=0,atol=1e-12)
    assert (p.train_DOI==p.doi_group.isin(tr.doi_group)).all()
    assert p.train_pair.equals(prior.pair_in_train)
    q=row_effect[(row_effect.split.eq("PCE_stratified_rows"))&row_effect.seed.eq(seed)].iloc[0]
    check(q,p.PCE_max_percent.to_numpy(),p.CDK_role_ridge.to_numpy())
    for phase in ("row_plain","doi_size_matched"):
        v=pd.read_csv(f"control_{phase}_{seed}.csv",encoding="utf-8-sig")
        assert len(v)==v.sample_id.nunique()
        q=row_effect[(row_effect.split.eq(phase))&row_effect.seed.eq(seed)].iloc[0]
        check(q,v.true_pce.to_numpy(),v.prediction.to_numpy())
        if phase=="doi_size_matched":
            assert not v.train_DOI.any()
    if seed==42:
        v=pd.read_csv("same_test_control_predictions.csv",encoding="utf-8-sig")
        assert v.sample_id.equals(p.sample_id) and v.doi_group.equals(p.doi_group)
        np.testing.assert_allclose(v.PCE_max_percent,p.PCE_max_percent,rtol=0,atol=1e-12)
        for row in direct.itertuples():
            check(row,v.PCE_max_percent.to_numpy(),v[row.model].to_numpy())
annex=pd.read_csv(hold/"conjugation"/"test_predictions.csv",encoding="utf-8-sig")
check(row_effect[row_effect.split.eq("original_DOI_test")].iloc[0],
      annex.PCE_max_percent.to_numpy(),annex.Reference_CDK_ridge.to_numpy())
print("VERIFIED",len(scores)+len(nested)+len(row_effect)+len(direct),"score rows and original five holdout memberships",flush=True)
