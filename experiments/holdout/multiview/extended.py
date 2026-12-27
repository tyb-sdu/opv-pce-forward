"""Compare sparse circular count fingerprints and compact nonlinear models."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import advanced
from advanced import e,D
stage=set(e.CONFIGS)

def more(name,family,view,method="direct",options=None,**params):
    e.put(name,family,view,method,**params)
    e.CONFIGS[name].update(options or {})

for name, radius, length, count in (("radius3",3,2048,False),("count3",3,2048,True)):
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=radius,fpSize=length,includeChirality=True)
    all_smiles=sorted(set(e.IDS.to_numpy().ravel()))
    pack={}
    for smiles in all_smiles:
        molecule=Chem.MolFromSmiles(smiles)
        assert molecule is not None
        if count:
            arr=generator.GetCountFingerprintAsNumPy(molecule)
            pack[smiles]=np.log1p(arr).astype(np.float32)
        else:
            pack[smiles]=generator.GetFingerprintAsNumPy(molecule)
    values=np.concatenate([np.stack([pack[smiles] for smiles in e.IDS[role]]) for role in e.IDS],axis=1)
    e.SET.views[name]=pd.DataFrame(values,columns=[f"{role}_fp_{i}" for role in e.IDS for i in range(length)])

more("radius3_LightGBM","LightGBM","radius3")
more("radius3_XGBoost","XGBoost","radius3")
more("count3_LightGBM","LightGBM","count3")
more("count3_XGBoost","XGBoost","count3")
more("count_cdk_LightGBM","LightGBM","cdk8+count3",n_estimators=400,num_leaves=28,learning_rate=.035)
more("count_cdk_XGBoost","XGBoost","cdk8+count3",n_estimators=340,max_depth=5,colsample_bytree=.15)
more("count_cdk_ridge","RidgeID","cdk8+count3","ridge",alpha=350,scale=5)
more("weighted_LightGBM","LightGBM","cdk4096",options={"paper_weight":.35})
more("weighted_XGBoost","XGBoost","morgan+cdk8",options={"paper_weight":.35})
more("MLP_cdk","MLP","cdk8",options={"hidden":[80,24],"alpha":8.,"projection":52})
more("MLP_multi","MLP","morgan+cdk8",options={"hidden":[96,24],"alpha":12.,"projection":36})

original=e.predict
def enhanced(train,other,config):
    f=config["family"]
    if "paper_weight" in config:
        x,z,ix,iz=e.matrices(train,other,f,config)
        params={**e.PREV["models"][f]["parameters"],**config["params"]}
        reg=e.model_for(f,params)
        counts=train.doi.map(train.doi.value_counts()).to_numpy(dtype=float)
        weights=counts**(-config["paper_weight"])
        kwargs={"categorical_feature":e.base.CATEGORICAL} if f=="LightGBM" else {}
        reg.fit(x,train.y,sample_weight=weights/weights.mean(),**kwargs)
        return reg.predict(z)
    if f=="MLP":
        hold=[]
        held=[]
        for view in config["view"].split("+"):
            for role in ("Donor","Acceptor"):
                a=train.views[view].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
                b=other.views[view].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
                svd=TruncatedSVD(n_components=config["projection"],random_state=42,n_iter=5)
                hold.append(svd.fit_transform(a))
                held.append(svd.transform(b))
        x,z=e.encode(pd.concat([train.process,train.flags],axis=1),
                     pd.concat([other.process,other.flags],axis=1),"ElasticNet")
        hold.append(x)
        held.append(z)
        x,z=np.column_stack(hold),np.column_stack(held)
        scale=StandardScaler().fit(x)
        x,z=scale.transform(x).astype(np.float32),scale.transform(z).astype(np.float32)
        y=train.y
        results=[]
        for seed in (42,106):
            net=MLPRegressor(hidden_layer_sizes=tuple(config["hidden"]),alpha=config["alpha"],learning_rate_init=.0015,
                             max_iter=190,n_iter_no_change=14,tol=.0006,batch_size=128,random_state=seed)
            net.fit(x,((y-y.mean())/y.std()).astype(np.float32))
            results.append(net.predict(z)*y.std()+y.mean())
        return np.mean(results,axis=0)
    return original(train,other,config)
e.predict=enhanced

if __name__=="__main__":
    if sys.argv[1]=="third-folds":
        names=[name for name in e.CONFIGS if name not in stage]
        jobs=[(name,n) for name in names for n in range(3)]
        np.random.default_rng(3283).shuffle(jobs)
        print("EXTRA_VALIDATION",len(jobs),flush=True)
        e.batch(jobs)
        (D/"third.done").write_text(str(len(jobs)))
    elif sys.argv[1]=="choose":
        selection=D/"selection.json"
        if selection.is_file() and not (D/"selection_first.json").exists():
            selection.replace(D/"selection_first.json")
        e.validation()
    elif sys.argv[1]=="report":
        e.report()
