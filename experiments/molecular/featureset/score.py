"""Lock feature combinations using development data and compare on the existing stratified holdout."""
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error
import features as f
from refine import add_extended

KEYS = ["molecule", "added", "dropped"]

def key(row):
    return tuple(row[k] for k in KEYS)

def freeze():
    tables = [pd.read_csv(f.OUT/name, keep_default_na=False) for name in ("anchors.csv", "candidates.csv")]
    cv = pd.concat(tables,ignore_index=True).sort_values(["r","mae",*KEYS],
                                              ascending=[False,True,True,True,True])
    assert cv.trees.eq(240).all() and not cv.duplicated(KEYS).any()
    cv.to_csv(f.OUT/"validation_rank.csv", index=False)
    primary = cv.loc[~cv.added.str.contains("R")]
    extra = cv.loc[cv.added.str.contains("R")]
    winners = [key(row) for _,row in primary.drop_duplicates("molecule").iterrows()]
    selected = winners[0]
    with_rms = key(extra.iloc[0])
    fixed = [(m,f.STANDARD,"none") for m in ("Morgan","Chemprop","Joint","Chemprop22","Joint22")]
    fixed += [(m,"","none") for m in ("Morgan","Chemprop","Joint")]
    fixed += [(m,f.STANDARD+"R","none") for m in ("Morgan","Chemprop","Joint")]
    tests = list(dict.fromkeys([*fixed, *winners]))
    plan = dict(winner=selected, by_molecule=winners, separate_morphology_arm=with_rms,
                evaluation=tests, criterion="Highest mean validation Pearson r, then lowest mean MAE",
                split_sha256=hashlib.sha256((f.ROOT/"split_assignments.csv").read_bytes()).hexdigest(),
                groups=f.GROUPS, omissions=f.DROP, representations=f.ROLES,
                parameters=f.extra_trees_params(), cv_candidates=len(cv))
    target = f.OUT/"evaluation_plan.json"
    text = json.dumps(plan,indent=2)
    if target.exists():
        assert target.read_text()==text
    else:
        target.write_text(text)
    print("LOCKED",selected, "supplementary",with_rms, "test_count",len(tests),flush=True)
    return selected, with_rms, tests, cv

def label(config):
    role,groups,removed = config
    return f"{role}_{groups or 'base'}_{removed}"

def evaluate():
    selected, with_rms, tests, cv = freeze()
    blocks = f.outer_blocks()
    add_extended(blocks,3,f.A,f.B)
    test_rows = pd.read_csv(f.ROOT/"split_assignments.csv").iloc[f.B].reset_index(drop=True)
    assert test_rows["set"].eq("test").all() and test_rows.sample_id.is_unique
    train_y = f.TRAIN["y"][f.A]
    for config in tests:
        name = label(config)
        path = f.OUT/f"{name}.npy"
        if path.exists():
            prediction=np.load(path)
        else:
            start=time.monotonic()
            prediction=f.train_one(config,blocks,train_y,240,threads=8)
            print("FITTED",name,"seconds",round(time.monotonic()-start,2),flush=True)
            assert np.isfinite(prediction).all() and prediction.shape==(len(f.B),)
            with path.with_suffix(".part").open("wb") as handle:
                np.save(handle,prediction)
            path.with_suffix(".part").replace(path)
        test_rows[name]=prediction
    previous=pd.read_csv(f.ROOT/"test_predictions.csv")
    assert previous.sample_id.equals(test_rows.sample_id)
    true=f.TRAIN["y"][f.B]
    test_rows["PCE_max_percent"]=true
    np.testing.assert_allclose(true,previous.PCE_max_percent,rtol=0,atol=1e-12)
    for mol in ("Morgan","Chemprop"):
        np.testing.assert_allclose(test_rows[label((mol,"","none"))],
                                   previous[mol+"_ExtraTrees"], rtol=0, atol=1e-11)
    scores=[]
    for config in tests:
        name=label(config)
        prediction=test_rows[name].to_numpy()
        info=cv.set_index(KEYS).loc[config]
        scores.append({"model":name, "test_n":len(true), "validation_r":info.r,
                       "r":float(pearsonr(true,prediction).statistic),
                       "mae":float(mean_absolute_error(true,prediction)),
                       "selected":config==selected,"includes_roughness":"R" in config[1]})
    summary=pd.DataFrame(scores).sort_values(["r","mae"],ascending=[False,True])
    summary.to_csv(f.OUT/"test_scores.csv",index=False)
    test_rows.to_csv(f.OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    print(summary.round(7).to_string(index=False))
    print("DONE",flush=True)

if __name__=="__main__":
    evaluate()
