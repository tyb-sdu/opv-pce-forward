"""Audit split identities and statistics, and quantify paired test-set uncertainty."""
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error
from search import OUT, HOLD, PREV, FAMILIES, base, old, rows, write_json
from refit import frozen_choices

def main():
    train=rows()
    test=old.read_frames()[1]
    inner=pd.read_csv(OUT/"inner_assignment.csv",encoding="utf-8-sig")
    preds=pd.read_csv(OUT/"test_predictions.csv",encoding="utf-8-sig")
    prev=pd.read_csv(PREV/"test_predictions.csv",encoding="utf-8-sig")
    historic=pd.read_csv(PREV/"test_scores.csv").set_index("model")
    scores=pd.read_csv(OUT/"test_scores.csv").set_index("model")
    choices=frozen_choices()
    options=pd.read_csv(OUT/"validation_scores.csv")
    assert choices["candidates"]==len(options) and len(options)==494
    assert train.sample_id.equals(inner.sample_id) and train.doi_group.equals(inner.doi_group)
    assert inner.groupby("doi_group").validation_block.nunique().eq(1).all()
    assert inner.validation_block.value_counts().eq(2016).all()
    assert set(inner.doi_group).isdisjoint(test.doi_group)
    assert set(train.sample_id).isdisjoint(test.sample_id)
    assert len(train)==6048 and len(test)==1254 and preds.sample_id.is_unique
    for frame in [prev,preds]:
        assert frame.sample_id.equals(test.sample_id)
        assert frame.doi_group.equals(test.doi_group)
        assert np.allclose(frame[base.LABEL],test[base.LABEL],atol=1e-12,rtol=0)
    for name in FAMILIES:
        winner=options.loc[options.name==name].sort_values(["mean_r","mean_mae"],ascending=[False,True]).iloc[0]
        assert json.loads(winner.parameters)==choices["models"][name]["parameters"]
        assert (OUT/"models"/(name+".joblib")).stat().st_size>0
    blend=sum(preds[name]*weight for name,weight in choices["ensemble"].items())
    np.testing.assert_allclose(blend,preds["Blend"],rtol=0,atol=1e-11)

    y=test[base.LABEL].to_numpy(dtype=float)
    for frame,table,names in [(preds,scores,[*FAMILIES,"Blend"]),(prev,historic,FAMILIES)]:
        for name in names:
            p=frame[name].to_numpy(dtype=float)
            np.testing.assert_allclose(
                [pearsonr(y,p).statistic,mean_absolute_error(y,p),root_mean_squared_error(y,p),r2_score(y,p)],
                table.loc[name,["pearson_r","mae_pce_pp","rmse_pce_pp","r_squared"]].to_numpy(dtype=float),
                atol=1e-10,rtol=0,
            )
    labels,doi=pd.factorize(test.doi_group)
    assert len(doi)==136
    rng=np.random.default_rng(42)
    repeat=5000
    draws=rng.multinomial(len(doi),np.full(len(doi),1/len(doi)),size=repeat)
    def by_group(v):
        return np.bincount(labels,weights=v,minlength=len(doi))
    def resample(p):
        vectors=np.column_stack([by_group(v) for v in (np.ones_like(y),y,p,y**2,p**2,y*p,np.abs(y-p))])
        n,sx,sy,ssx,ssy,sxy,sae=(draws@vectors).T
        corr=(n*sxy-sx*sy)/np.sqrt((n*ssx-sx*sx)*(n*ssy-sy*sy))
        return np.array([corr,sae/n])
    def ci(v):
        return np.quantile(v,[.025,.975],axis=1).T.tolist()
    report={}
    baseline=resample(prev.GBRT.to_numpy())
    for name in [*FAMILIES,"Blend"]:
        ref=scores.loc[name,"baseline"]
        current=resample(preds[name].to_numpy())
        paired=current-resample(prev[ref].to_numpy())
        interval=ci(paired)
        report[name]={"reference":ref,"r_mae":ci(current),
                      "delta_r_mae":interval,"vs_original_GBRT":ci(current-baseline)}
        print(f"{name:<12} delta r CI {interval[0][0]:+.4f} {interval[0][1]:+.4f} vs orig GBRT {ci(current-baseline)[0][0]:+.4f} {ci(current-baseline)[0][1]:+.4f}")
    write_json(OUT/"test_audit.json",{
        "sample_counts":[len(train),len(test)], "test_doi_count":len(doi),
        "paired_doi_resamples":repeat, "seed":42, "confidence_level":.95,
        "intervals":report,"comparisons":"descriptive, unadjusted for multiple comparisons or previous benchmark reuse",
        "test_prediction_sha256":hashlib.sha256((OUT/"test_predictions.csv").read_bytes()).hexdigest()
    })
    print("VERIFIED",len(options),"validation configurations",len(scores),"final predictors on",len(test),"rows")
if __name__=="__main__":
    main()
