from pathlib import Path
import sys
import json
import hashlib
from dataclasses import dataclass
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

OUT = Path(__file__).resolve().parent
HOLD = OUT.parent
sys.path.insert(0,str(HOLD/"tuning"))
from search import base, old, encode, fit, model_for
from refit import frozen_choices

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load():
    train,test=old.read_frames()
    assert digest(old.SOURCE)==old.META["source_sha256"]
    reference=pd.read_csv(HOLD/"cdk"/"test_predictions.csv",encoding="utf-8-sig")
    assert reference.sample_id.equals(test.sample_id) and reference.doi_group.equals(test.doi_group)
    assert set(train.doi_group).isdisjoint(test.doi_group)
    assignment=pd.read_csv(HOLD/"tuning"/"inner_assignment.csv")
    assert assignment.sample_id.equals(train.sample_id)
    assert assignment.groupby("doi_group").validation_block.nunique().eq(1).all()
    all_data=pd.concat([train,test],ignore_index=True)
    process,molecular,identities,_=base.featurize(all_data[old.INPUTS])
    assert not identities.isna().any().any()
    assert (len(train),len(test))==(6048,1254)
    views={"morgan":molecular.filter(regex=r"^(Donor|Acceptor)_fp_\d+$")}
    path=HOLD/"cdk"
    with (path/"molecule_index.tsv").open() as f:
        ids={s:int(i) for i,s in (line.rstrip("\n").split("\t",1) for line in f)}
    with (path/"fingerprints.tsv").open() as f:
        rows=list(line.rstrip("\n").split("\t") for line in f)
    assert len(rows)==len(ids)==1297
    assert list(range(len(rows)))==[int(row[0]) for row in rows]
    blocks=np.asarray([[np.frombuffer(s.encode(),dtype=np.uint8)-48 for s in row[1:]] for row in rows])
    assert blocks.shape==(1297,3,1024) and np.isin(blocks,[0,1]).all()
    for j,method in enumerate(("cdk7","cdk8","ecfp4")):
        values=np.concatenate([blocks[identities[role].map(ids).to_numpy(),j] for role in identities],axis=1)
        views[method]=pd.DataFrame(values,columns=views["morgan"].columns)
    return train, test, reference, assignment, all_data, process, molecular[base.POLYMER], identities, views

@dataclass(frozen=True)
class Features:
    process: pd.DataFrame
    flags: pd.DataFrame
    identities: pd.DataFrame
    doi: pd.Series
    views: dict
    y: np.ndarray

    def slice(self, selected):
        def subset(table):
            return table.iloc[selected].reset_index(drop=True)
        return Features(subset(self.process),subset(self.flags),subset(self.identities),subset(self.doi),
                        {key: subset(value) for key,value in self.views.items()}, self.y[selected])

def fingerprint_frame(rows, view):
    frames=[rows.process,rows.flags]
    for j,key in enumerate(view.split("+")):
        raw=rows.views[key].copy(deep=False)
        if j:
            raw=raw.rename(columns=lambda name: name[:name.rfind("_")+1]+str(int(name.rsplit("_",1)[1])+1024*j))
        frames.append(raw)
    return pd.concat(frames,axis=1)

def process_groups(rows, contextual):
    ids=rows.identities.copy()
    ids["Pair"] = ids.Donor + "\x1f" + ids.Acceptor
    if contextual:
        categories=rows.process[base.CATEGORICAL].astype(str)
        for c in categories:
            for key in ("Donor","Acceptor","Pair"):
                ids[f"{key}_{c}"]=ids[key]+"\x1f"+categories[c]
        ratio=pd.to_numeric(rows.process["DA_ratio_num"],errors="coerce")
        ratio=ratio.where(ratio.gt(0))
        lr=np.log2(ratio)
        ratio_bin=np.where(lr.isna(), "missing", np.round(lr.fillna(0)*3).astype(int).astype(str))
        ids["Pair_ratio"]=ids.Pair+"\x1f"+ratio_bin
    return ids

def exact_statistics(fit_rows, query, contextual, same_rows, balance):
    known=process_groups(fit_rows,contextual)
    target=known if same_rows else process_groups(query,contextual)
    fit_doi=fit_rows.doi.to_numpy()
    doi_total=pd.DataFrame({"doi":fit_doi,"pce":fit_rows.y}).groupby("doi").pce.agg(["sum","size"])
    center=np.full(len(query.y),fit_rows.y.mean())
    if same_rows:
        per=doi_total.reindex(query.doi)
        center=(fit_rows.y.sum()-per["sum"].to_numpy())/(len(fit_rows.y)-per["size"].to_numpy())
    out={}
    values={}
    posterior={}
    for name in known.columns:
        entries=pd.DataFrame({"key":known[name],"doi":fit_doi,"pce":fit_rows.y})
        by_paper=entries.groupby(["key","doi"],sort=False).pce.agg(["sum","size"])
        if balance:
            by_paper["mass"]=by_paper["sum"]/by_paper["size"]
            by_paper["count"]=1.0
        else:
            by_paper["mass"]=by_paper["sum"]
            by_paper["count"]=by_paper["size"]
        by_paper["papers"]=1
        totals=by_paper[["mass","count","papers"]].groupby(level=0,sort=False).sum()
        totals=totals.reindex(target[name]).fillna(0).to_numpy()
        if same_rows:
            keys=pd.MultiIndex.from_arrays([target[name],query.doi],names=["key","doi"])
            own=by_paper.reindex(keys)[["mass","count","papers"]].fillna(0).to_numpy()
            totals=totals-own
        mass,count,papers=totals.T
        base_name=name.split("_",1)[0]
        if name=="Pair":
            prior=(posterior["Donor"]+posterior["Acceptor"])/2
        else:
            prior=posterior.get(base_name,center)
        strength=2 if balance else 8
        soft=(mass + strength*prior)/(count+strength)
        fast=(mass + .25*strength*prior)/(count+.25*strength)
        out[name+"_pce"]=soft
        out[name+"_local_pce"]=fast
        out[name+"_support"]=np.log1p(papers)
        posterior[name]=soft
        values[name]=papers
    return pd.DataFrame(out),pd.DataFrame(values)

def assemble(fit_rows, query, method, context, balance):
    train= fingerprint_frame(fit_rows,method)
    test= fingerprint_frame(query,method)
    a,b=exact_statistics(fit_rows,fit_rows,context,True,balance),exact_statistics(fit_rows,query,context,False,balance)
    for x,y in ((a[0],b[0]),):
        train=pd.concat([train,x],axis=1)
        test=pd.concat([test,y],axis=1)
    return train,test,a[1],b[1]
