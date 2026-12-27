"""Extend the training-only search with wider bit vectors and fingerprint projections."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.impute import SimpleImputer

import experiment as e
import features

D=e.OUT
p=D/"path8_4096.tsv"
with (e.HOLD/"cdk"/"molecule_index.tsv").open() as source:
    ids={s:int(i) for i,s in (line.rstrip("\n").split("\t",1) for line in source)}
with p.open() as source:
    read=[line.rstrip("\n").split("\t",1) for line in source]
assert [int(i) for i,_ in read]==list(range(len(ids)))
bits=np.asarray([np.frombuffer(s.encode(),dtype=np.uint8)-48 for _,s in read])
assert bits.shape==(1297,4096) and np.isin(bits,[0,1]).all() and bits.any(axis=1).all()
wide=pd.DataFrame(np.concatenate([bits[e.IDS[role].map(ids).to_numpy()] for role in e.IDS],axis=1),
    columns=[f"{role}_fp_{i}" for role in e.IDS for i in range(4096)])
e.SET.views["cdk4096"]=wide

def joined(rows,view):
    frames=[rows.process,rows.flags]
    start=0
    for key in view.split("+"):
        raw=rows.views[key].copy(deep=False)
        if start:
            raw=raw.rename(columns=lambda name: name.rsplit("_",1)[0]+"_"+str(int(name.rsplit("_",1)[1])+start))
        frames.append(raw)
        start+=len(raw.columns)//2
    return pd.concat(frames,axis=1)
e.fingerprint_frame=joined

original=e.matrices
def advanced_matrices(train,other,name,config):
    proc_a,proc_b=train.process.copy(),other.process.copy()
    mode=config.get("encoding","")
    if "svd" in mode:
        for role in ("Donor","Acceptor"):
            a=train.views[config["view"].split("+")[0]].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
            b=other.views[config["view"].split("+")[0]].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
            svd=TruncatedSVD(n_components=24,random_state=42,n_iter=6)
            za=svd.fit_transform(a)
            zb=svd.transform(b)
            columns=[f"{role}_projection_{i}" for i in range(24)]
            proc_a=pd.concat([proc_a,pd.DataFrame(za,columns=columns)],axis=1)
            proc_b=pd.concat([proc_b,pd.DataFrame(zb,columns=columns)],axis=1)
    if "poly" in mode:
        num=[c for c in train.process.columns if c not in e.base.CATEGORICAL]
        prep=SimpleImputer(strategy="median")
        a=prep.fit_transform(train.process[num])
        z=prep.transform(other.process[num])
        transform=StandardScaler().fit(a)
        a=transform.transform(a).clip(-6,6)
        z=transform.transform(z).clip(-6,6)
        poly=PolynomialFeatures(2,include_bias=False)
        a=poly.fit_transform(a)
        z=poly.transform(z)
        columns=[f"DerivedProcess_{i}" for i in range(a.shape[1])]
        proc_a=pd.concat([proc_a,pd.DataFrame(a,columns=columns)],axis=1)
        proc_b=pd.concat([proc_b,pd.DataFrame(z,columns=columns)],axis=1)
    if mode:
        train=e.Features(proc_a,train.flags,train.identities,train.doi,train.views,train.y)
        other=e.Features(proc_b,other.flags,other.identities,other.doi,other.views,other.y)
    return original(train,other,name,config)
e.matrices=advanced_matrices

first=set(e.CONFIGS)
for family in ("LightGBM","XGBoost","CatBoost"):
    e.put("wide_direct_"+family,family,"cdk4096")
    e.put("wide_identity_"+family,family,"cdk4096","identity")
for family in ("LightGBM","XGBoost"):
    for v in ("cdk8","morgan"):
        tag=f"svd_{family}_{v}"
        e.put(tag,family,v,"identity")
        e.CONFIGS[tag]["encoding"]="svd"
for a,scale in ((60,3),(150,6),(350,9)):
    e.put(f"wide_ridge_{a}","RidgeID","cdk4096","ridge",alpha=a,scale=scale)
    e.put(f"poly_ridge_{a}","RidgeID","morgan+cdk8","ridge",alpha=a,scale=scale)
    e.CONFIGS[f"poly_ridge_{a}"]["encoding"]="poly"
e.put("wide_LightGBM_moderate","LightGBM","cdk4096","context",num_leaves=20,learning_rate=.04,n_estimators=420,min_child_samples=25)
e.put("svd_LightGBM_wide","LightGBM","cdk4096","identity",num_leaves=24,n_estimators=340)
e.CONFIGS["svd_LightGBM_wide"]["encoding"]="svd"
e.put("wide_Context_residual","LightGBM","cdk4096","residual",num_leaves=20,n_estimators=430)

def launch():
    if sys.argv[1]=="extra-folds":
        names=[name for name in e.CONFIGS if name not in first]
        jobs=[(name,i) for name in names for i in range(3)]
        rng=np.random.default_rng(2026)
        rng.shuffle(jobs)
        print("ADDITIONAL_FOLDS",len(names),len(jobs),flush=True)
        e.batch(jobs)
        (D/"extra.done").write_text(str(len(jobs)))
    elif sys.argv[1]=="choose":
        # Preserve the initial search before selecting from the full candidate set.
        selection=D/"selection.json"
        if selection.is_file() and not (D/"selection_first.json").exists():
            selection.replace(D/"selection_first.json")
        e.validation()
    elif sys.argv[1]=="report":
        e.report()
    else:
        raise ValueError(sys.argv[1])
if __name__=="__main__":
    launch()
