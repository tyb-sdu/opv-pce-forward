"""Matched test rows, selectively remove training overlaps and equalize training size."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from compare_more import e, core, ROOT, Y, PRIOR_PARAMS, obtain_indices, features, feature_keys, metric

SAMPLES=e.DATA[["sample_id","doi_group"]]
KEYS=feature_keys()
IDENTITY={role:e.SET.identities[role].to_numpy() for role in ("Donor","Acceptor")}
PAIR=pd.Series(IDENTITY["Donor"])+"\x1f"+pd.Series(IDENTITY["Acceptor"])
DOI=SAMPLES.doi_group.reset_index(drop=True)
STRAT=__import__("compare_stratified").BIN.codes
MAIN_SEED=42
A,B=obtain_indices(MAIN_SEED)
BLOCKS=8

def match_size_by_pce(a,purge,random):
    result=[]
    for label in np.unique(STRAT[a]):
        pool=a[STRAT[a]==label]
        n=int((STRAT[purge]==label).sum())
        result.extend(random.choice(pool,n,replace=False))
    result=np.asarray(sorted(result),dtype=int)
    assert len(result)==len(purge)
    assert np.array_equal(np.bincount(STRAT[result]),np.bincount(STRAT[purge]))
    return result

def score(a,b):
    assert not np.intersect1d(a,b).size
    train,test=features(a,b)
    return np.asarray(core.predict(train,test,a,b,PRIOR_PARAMS),dtype=float).reshape(-1)

def requested_blocks(vector):
    units=sorted(set(vector[B].tolist()))
    np.random.default_rng(42).shuffle(units)
    for index in range(BLOCKS):
        blockset=set(units[index::BLOCKS])
        target=B[vector[B].isin(blockset).to_numpy()]
        yield index,blockset,target

def run_one(job):
    name,index,block_values,target=job
    vector=DOI if name=="doi" else PAIR
    purge=A[~vector[A].isin(block_values).to_numpy()]
    assert not set(vector[purge])&set(vector[target])
    random=match_size_by_pce(A,purge,np.random.default_rng(924+index))
    return name,index,target,score(purge,target),score(random,target),len(purge)

def main():
    core.prepare_data()
    jobs=[]
    for name,values in (("doi",DOI),("pair",PAIR)):
        jobs.extend((name,i,g,b) for i,g,b in requested_blocks(values))
    with ProcessPoolExecutor(max_workers=8) as pool:
        result=list(pool.map(run_one,jobs))
    book=pd.read_csv(ROOT.parent/"stratified"/"splits"/"test_predictions_42.csv",encoding="utf-8-sig")
    assert book.sample_id.equals(SAMPLES.sample_id.iloc[B].reset_index(drop=True))
    basepred=book.CDK_role_ridge.to_numpy()
    values={"original":basepred}
    counts=[]
    index={row:pos for pos,row in enumerate(B)}
    for key in ("doi","pair"):
        for variant in ("purge","random_same_count_and_PCE"):
            values[key+"_"+variant]=np.full(len(B),np.nan)
    for key,fold,b,p,q,n in result:
        idx=np.asarray([index[r] for r in b])
        assert np.isnan(values[key+"_purge"][idx]).all()
        values[key+"_purge"][idx]=p
        values[key+"_random_same_count_and_PCE"][idx]=q
        counts.append(dict(dropped_type=key,block=fold,train=n,test=len(b)))
    duplicate=A[~np.isin(KEYS[A],KEYS[B])]
    assert not np.isin(KEYS[duplicate],KEYS[B]).any()
    values["exact_input_purge"]=score(duplicate,B)
    values["exact_input_random_same_count_and_PCE"]=score(match_size_by_pce(A,duplicate,np.random.default_rng(842)),B)
    counts.append(dict(dropped_type="exact_input",block=0,train=len(duplicate),test=len(B)))
    summary=[]
    pred_y=Y[B]
    for key,p in values.items():
        summary.append(dict(model=key,**metric(pred_y,p)))
    out=pd.DataFrame(summary)
    out.to_csv(ROOT/"same_test_control_scores.csv",index=False)
    pd.DataFrame(counts).to_csv(ROOT/"same_test_control_counts.csv",index=False)
    book[["sample_id","doi_group","PCE_max_percent"]].assign(**values).to_csv(
        ROOT/"same_test_control_predictions.csv",index=False,encoding="utf-8-sig")
    print(out.round(6).to_string(index=False),flush=True)
    print(pd.DataFrame(counts).groupby("dropped_type").train.agg(["min","max","mean"]).to_string(),flush=True)
    print("SAME TEST COMPLETE",flush=True)

if __name__=="__main__":
    main()
