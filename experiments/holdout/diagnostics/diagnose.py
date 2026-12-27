"""Audit the frozen benchmark without selecting a test-driven model."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

OUT=Path(__file__).resolve().parent
HOLD=OUT.parent
sys.path.insert(0,str(HOLD/"roles"))
import role_effects as roles

e=roles.e
LABEL=e.LABEL
N=e.N
TEST=e.TEST
PRED=HOLD/"conjugation"/"test_predictions.csv"

def r(y,p):
    return float(pearsonr(y,p).statistic) if len(y)>2 and np.ptp(y)>1e-9 and np.ptp(p)>1e-9 else np.nan

def record(key,y,p,mask,groups):
    true,pred=y[mask],p[mask]
    return dict(group=key,n=len(true),doi=int(groups[mask].nunique()),mean_pce=true.mean(),sd_pce=true.std(),
                sd_prediction=pred.std(),r=r(true,pred),mae=np.abs(pred-true).mean(),
                rmse=np.sqrt(np.mean((pred-true)**2)),bias=np.mean(pred-true))

def audit_repeated_inputs(all_features, fits, held, ids, yall):
    readable=pd.concat([all_features.process,all_features.flags,all_features.identities],axis=1)
    readable["__key"]=readable.groupby(list(readable.columns),dropna=False,sort=False).ngroup()
    key=readable.__key
    panel=pd.DataFrame({"key":key,"doi":all_features.doi,"pce":yall})
    print("Exact-input blocks",len(panel),key.nunique())
    print("Holdout rows with a train exact match",int(key.iloc[held].isin(key.iloc[fits]).sum()))
    entries={}
    for label,mask in [("all",np.ones(len(panel),dtype=bool)),("train",np.arange(len(panel))<len(fits)),
                       ("test",np.arange(len(panel))>=len(fits))]:
        a=panel.loc[mask]
        g=a.groupby("key").pce.agg(["count","min","max","mean"])
        residual=a.pce-a.key.map(g["mean"])
        var_out=float(np.square(residual).sum()/np.square(a.pce-a.pce.mean()).sum())
        doi=a.groupby("key").doi.nunique()
        duplicate=g[g["count"]>1]
        spread=(duplicate["max"]-duplicate["min"])
        entries[label]={
          "same_recorded_input_groups":len(duplicate),"rows_in_groups":int(duplicate["count"].sum()),
          "groups_spanning_doi":int(doi.gt(1).sum()),"groups_spread_gt2_pp":int(spread.gt(2).sum()),
          "groups_spread_gt5_pp":int(spread.gt(5).sum()),
          "variance_within_exact_inputs_fraction":var_out,
        }
        if label=="test":
            entries[label]["descriptive_in_sample_oracle_r"]=float(np.sqrt(1-var_out))
    x=panel.groupby("key").doi.nunique()
    g=panel.groupby("key").pce.agg(["count","min","max"])
    same=g.loc[g.index.isin(x[x.gt(1)].index)]
    entries["cross_paper"]={
       "count":len(same),"rows":int(same["count"].sum()),
       "span_gt2_pp":int((same["max"]-same["min"]).gt(2).sum()),
       "span_gt5_pp":int((same["max"]-same["min"]).gt(5).sum()),
    }
    print("Recorded input ambiguity",json.dumps(entries))
    return entries

def ablation(train,test):
    spec=roles.PREDICTORS["cdk_additive"]
    proc_a,proc_b=roles.prepare_process(train,test)
    d=roles.input_block(train,test,"Donor",spec)
    a=roles.input_block(train,test,"Acceptor",spec)
    m_a=sparse.hstack([d[0],a[0]],format="csr")
    m_b=sparse.hstack([d[1],a[1]],format="csr")
    miss=[]
    cols=e.base.PROCESS_NUMERIC+["Spin_first_rpm"]
    for rows in (train,test):
        num=rows.process[cols].notna()
        cat=rows.process[e.base.CATEGORICAL].ne(e.base.MISSING)
        tab=pd.concat([num,cat,rows.flags.fillna(0)],axis=1).astype(float)
        miss.append(sparse.csr_matrix(tab.to_numpy()*3))
    pairs={
      "molecule_fingerprints_plus_exact_ids_and_process":(sparse.hstack([proc_a,m_a],format="csr"),sparse.hstack([proc_b,m_b],format="csr")),
      "molecule_fingerprints_plus_exact_ids":(m_a,m_b),
      "molecules_plus_process_availability_and_polymer_flags":(sparse.hstack([miss[0],m_a],format="csr"),sparse.hstack([miss[1],m_b],format="csr")),
      "process_and_polymer_flags":(proc_a,proc_b),
    }
    result={}
    for name,(x,z) in pairs.items():
        beta,inter=roles.fit_coefficients(x,train.y,spec["penalty"],train.doi,0.,None)
        p=z@beta+inter
        assert p.shape==(len(test.y),) and np.isfinite(p).all()
        result[name]=p
    return result

def main():
    train_ix,test_ix=np.arange(N),np.arange(N,N+len(TEST))
    assert len(TEST)==1254 and TEST.doi_group.nunique()==136 and e.TRAIN.doi_group.nunique()==540
    assert not set(e.TRAIN.doi_group)&set(TEST.doi_group)
    raw=e.SET
    tr,te=raw.slice(train_ix),raw.slice(test_ix)
    pred=pd.read_csv(PRED,encoding="utf-8-sig")
    assert pred.sample_id.equals(TEST.sample_id) and pred.doi_group.equals(TEST.doi_group)
    y=TEST[LABEL].to_numpy()
    np.testing.assert_allclose(y,pred[LABEL],rtol=0,atol=1e-12)
    p=pred.Fixed_average_with_reference.to_numpy()
    assert abs(r(y,p)-.819973217651)<1e-9
    seen_d=te.identities.Donor.isin(tr.identities.Donor).to_numpy()
    seen_a=te.identities.Acceptor.isin(tr.identities.Acceptor).to_numpy()
    seen_pair=e.process_groups(te,False).Pair.isin(e.process_groups(tr,False).Pair).to_numpy()
    process_known=(te.process[e.base.PROCESS_NUMERIC+["Spin_first_rpm"]].notna().sum(axis=1)
                     +te.process[e.base.CATEGORICAL].ne(e.base.MISSING).sum(axis=1)).to_numpy()
    groups=TEST.doi_group
    assert not np.any(seen_pair&(~seen_d|~seen_a))
    records=[]
    condition = {
       "All":np.ones(len(y),dtype=bool),
       "Seen exact pair":seen_pair,
       "Both seen but new pair":seen_d&seen_a&~seen_pair,
       "Only donor unseen":~seen_d&seen_a,
       "Only acceptor unseen":seen_d&~seen_a,
       "Both unseen":~seen_d&~seen_a,
       "Any donor unseen":~seen_d,
       "Any acceptor unseen":~seen_a,
       "0–4 process values":process_known<=4,
       "5–8 process values":(5<=process_known)&(process_known<=8),
       "All 9 process values":process_known==9,
       "Measured PCE <5%":y<5,
       "Measured PCE 5–15%":(y>=5)&(y<15),
       "Measured PCE >=15%":y>=15,
    }
    for name,mask in condition.items():
        records.append(record(name,y,p,mask,groups))
    for name,frame in TEST.groupby("source_workbook"):
        records.append(record("Source "+name,y,p,TEST.index.isin(frame.index),groups))
    table=pd.DataFrame(records)
    table.to_csv(OUT/"subgroup_score_diagnostics.csv",index=False)
    print(table.round(4).to_string(index=False))

    residual=pd.DataFrame({"doi":groups,"truth":y,"pred":p})
    residual["error"]=residual.pred-residual.truth
    paper_stats=residual.groupby("doi").agg(n=("error","size"),bias=("error","mean"),
        squared_error=("error",lambda x:float(np.square(x).sum())))
    ratio=float((paper_stats.n*paper_stats.bias**2).sum()/paper_stats.squared_error.sum())
    paper_averages=residual.groupby("doi")[["truth","pred"]].mean()
    demeaned=residual[["truth","pred"]]-residual.groupby("doi")[["truth","pred"]].transform("mean")
    refs=e.process_groups(te,False).Pair
    group_by_doi_and_pair=[groups,refs]
    dwp=residual[["truth","pred"]]-residual.groupby(group_by_doi_and_pair)[["truth","pred"]].transform("mean")
    group_size=residual.groupby(group_by_doi_and_pair).truth.transform("size")
    polarity={
      "paper_mean_bias_fraction_of_sse":ratio,
      "between_paper_mean_r_equal_doi_weight":r(paper_averages.truth.to_numpy(),paper_averages.pred.to_numpy()),
      "within_doi_centered_r":r(demeaned.truth.to_numpy(),demeaned.pred.to_numpy()),
      "within_exact_pair_in_doi_centered_r":r(dwp.truth.to_numpy(),dwp.pred.to_numpy()),
      "same_pair_and_doi_rows_in_repeated_groups":int(group_size.gt(1).sum()),
      "ten_largest_error_papers_sse_fraction":float(paper_stats.squared_error.nlargest(10).sum()/paper_stats.squared_error.sum()),
      "paper_median_sample_n":float(paper_stats.n.median()),
    }
    print("Paper-level diagnostics",json.dumps(polarity))
    all_labels=np.r_[e.TRAIN[LABEL].to_numpy(),y]
    ambiguity=audit_repeated_inputs(raw,train_ix,test_ix,e.IDS,all_labels)

    results=[]
    for b in (0,1,2,-1):
        ii=np.flatnonzero(e.BLOCK!=b) if b>=0 else train_ix
        jj=np.flatnonzero(e.BLOCK==b) if b>=0 else test_ix
        x,z=raw.slice(ii),raw.slice(jj)
        assert set(x.doi).isdisjoint(z.doi)
        actual=all_labels[jj]
        estimates=ablation(x,z)
        if b==-1:
            np.testing.assert_allclose(estimates["molecule_fingerprints_plus_exact_ids_and_process"],
                                       pred.Reference_CDK_ridge,rtol=0,atol=1e-10)
        for name,v in estimates.items():
            results.append(dict(split=b,model=name,n=len(actual),pearson_r=r(actual,v),
                                mae=mean_absolute_error(actual,v)))
    tbl=pd.DataFrame(results)
    tbl.to_csv(OUT/"matched_ablation.csv",index=False)
    means=tbl[tbl.split.ge(0)].groupby("model")[["pearson_r","mae"]].mean().add_prefix("3_train_folds_mean_")
    print(tbl[tbl.split.eq(-1)].drop(columns=["split","n"]).merge(means,on="model").round(5).to_string(index=False))
    (OUT/"diagnostics.json").write_text(json.dumps({"paper":polarity,"recorded_identical_inputs":ambiguity,
                  "source":{"model":str(PRED.relative_to(HOLD)),"fixed_split_sha256":e.digest(HOLD/"split_assignments.csv")}},
                  indent=2,ensure_ascii=False),encoding="utf-8")
    print("DIAGNOSTIC COMPLETE",flush=True)

if __name__=="__main__":
    main()
