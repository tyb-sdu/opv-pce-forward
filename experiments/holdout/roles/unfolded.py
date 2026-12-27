"""Compare unfolded Morgan fragment inputs using a train-only vocabulary."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

import role_effects as experiment

e = experiment.e
OUT = experiment.OUT / "unfolded"
IDENTITIES = e.IDS
CACHE = {}
CONFIGURATIONS = {
    "Unfolded_Ridge_r2": ("Ridge", 2, 2, "count", 390, 0),
    "Unfolded_Ridge_r3": ("Ridge", 3, 2, "count", 550, 0),
    "Unfolded_Ridge_binary_r3": ("Ridge", 3, 2, "binary", 400, 0),
    "Unfolded_Ridge_exact_id_r3": ("Ridge", 3, 2, "count", 500, 7),
    "Unfolded_Ridge_exact_id_r2": ("Ridge", 2, 3, "count", 350, 7),
    "Unfolded_LightGBM_r2": ("LightGBM", 2, 3, "count", 330, 0),
    "Unfolded_LightGBM_r3": ("LightGBM", 3, 4, "count", 330, 0),
    "Unfolded_LightGBM_binary_r3": ("LightGBM", 3, 4, "binary", 330, 0),
    "Unfolded_XGBoost_r2": ("XGBoost", 2, 3, "count", 310, 0),
    "Unfolded_XGBoost_r3": ("XGBoost", 3, 4, "count", 310, 0),
}

def fragments(radius):
    if radius not in CACHE:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, includeChirality=True)
        result = {}
        for smiles in sorted(set(IDENTITIES.to_numpy().ravel())):
            molecule = Chem.MolFromSmiles(smiles)
            assert molecule is not None
            result[smiles] = generator.GetSparseCountFingerprint(molecule).GetNonzeroElements()
        CACHE[radius] = result
    return CACHE[radius]

def selected_columns(train, cache, minimum):
    counts = Counter()
    for smiles in sorted(set(train)):
        counts.update(cache[smiles].keys())
    selected = sorted(key for key, count in counts.items() if count >= minimum)
    assert selected
    return {key: index for index, key in enumerate(selected)}

def matrix(smiles, cache, selected, mode):
    rows, cols, values = [], [], []
    for index, mol in enumerate(smiles):
        for fragment, count in cache[mol].items():
            place = selected.get(fragment)
            if place is None:
                continue
            rows.append(index)
            cols.append(place)
            values.append(1 if mode == "binary" else np.log1p(count))
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(smiles),len(selected)), dtype=np.float32)

def get_input(train, test, radius, minimum, mode, exact):
    cache = fragments(radius)
    a, b = experiment.prepare_process(train, test)
    train_data, test_data = [a], [b]
    for role in ("Donor", "Acceptor"):
        vocab = selected_columns(train.identities[role], cache, minimum)
        a = matrix(train.identities[role],cache,vocab,mode)
        b = matrix(test.identities[role],cache,vocab,mode)
        # This normalization is computed over training rows and is shared with the held-out rows.
        density = np.sqrt(np.mean(np.asarray(a.power(2).sum(axis=1)).ravel()))
        train_data.append(a * (10/density))
        test_data.append(b * (10/density))
        if exact:
            encoder = OneHotEncoder(handle_unknown="ignore",sparse_output=True)
            train_data.append(exact*encoder.fit_transform(train.identities[[role]]))
            test_data.append(exact*encoder.transform(test.identities[[role]]))
    return sparse.hstack(train_data, format="csr"), sparse.hstack(test_data, format="csr")

def fit_split(block):
    if block >= 0:
        ti, vi = np.flatnonzero(e.BLOCK!=block), np.flatnonzero(e.BLOCK==block)
    else:
        ti, vi = np.arange(e.N), np.arange(e.N,e.N+len(e.TEST))
    train, test = e.SET.slice(ti), e.SET.slice(vi)
    assert set(train.doi).isdisjoint(test.doi)
    outputs={}
    features={}
    for name,(family,radius,minimum,mode,value,exact) in CONFIGURATIONS.items():
        key=(radius,minimum,mode,exact)
        if key not in features:
            features[key]=get_input(train,test,*key)
        x,z=features[key]
        if family=="Ridge":
            model=Ridge(alpha=value,solver="lsqr",tol=1e-6)
        elif family=="LightGBM":
            model=LGBMRegressor(n_estimators=value,learning_rate=.035,max_depth=6,num_leaves=34,
                               min_child_samples=25,colsample_bytree=.35,reg_lambda=6,random_state=42,
                               deterministic=True,force_col_wise=True,n_jobs=2,verbosity=-1)
        else:
            model=XGBRegressor(n_estimators=value,learning_rate=.035,max_depth=5,min_child_weight=5,
                               colsample_bytree=.23,subsample=.87,reg_lambda=8,reg_alpha=.4,
                               tree_method="hist",max_bin=63,n_jobs=2,random_state=42)
        # XGBoost interprets absent CSR entries as missing. Explicit dense zeros preserve absent fragments.
        if family=="XGBoost":
            x,z=x.toarray().astype(np.float32), z.toarray().astype(np.float32)
        model.fit(x,train.y)
        outputs[name]=np.asarray(model.predict(z),dtype=float).reshape(-1)
        assert np.isfinite(outputs[name]).all() and len(outputs[name])==len(vi)
        print("Fit",name,block,"columns",x.shape[1],flush=True)
    np.savez(OUT / f"predictions_{block}.npz",**outputs)

def select():
    toy = {"AA": {1:1, 2:1}, "BB": {1:1, 3:1}, "CC": {99:1}}
    assert selected_columns(["AA","AA","BB"],toy,2)=={1:0}
    y=e.SET.y[:e.N]
    rows=[]
    for name in CONFIGURATIONS:
        values=[]
        for i in range(3):
            with np.load(OUT/f"predictions_{i}.npz") as p:
                values.append(pearsonr(y[e.BLOCK==i],p[name]).statistic)
        rows.append({"model":name,"mean_r":np.mean(values),**{f"r{i}":r for i,r in enumerate(values)}})
    table=pd.DataFrame(rows).sort_values("mean_r",ascending=False)
    table.to_csv(OUT/"validation_scores.csv",index=False)
    names=table.model.head(3).tolist()
    plan={"selected":names,"configurations":CONFIGURATIONS,"split_sha256":e.digest(e.HOLD/"split_assignments.csv")}
    (OUT/"selection.json").write_text(json.dumps(plan,indent=2))
    print(table.round(6).to_string(index=False),flush=True)
    print("VOCABULARY AND MODEL SELECTION LOCKED",flush=True)

def score_test():
    plan=json.loads((OUT/"selection.json").read_text())
    assert plan["split_sha256"]==e.digest(e.HOLD/"split_assignments.csv")
    hold=pd.read_csv(experiment.PREVIOUS/"test_predictions.csv",encoding="utf-8-sig")
    assert hold.sample_id.equals(e.TEST.sample_id) and hold.doi_group.equals(e.TEST.doi_group)
    y=e.TEST[experiment.LABEL].to_numpy()
    np.testing.assert_allclose(hold[experiment.LABEL],y,atol=1e-12,rtol=0)
    values=np.load(OUT/"predictions_-1.npz")
    predictions={name:values[name] for name in CONFIGURATIONS}
    predictions["Unfolded_train_selected_average"]=np.mean([values[name] for name in plan["selected"]],axis=0)
    predictions["Previous_best"]=hold.New_and_prior_blend.to_numpy()
    predictions["Unfolded_with_previous"]=.5*(predictions["Unfolded_train_selected_average"]+predictions["Previous_best"])
    ranking=pd.DataFrame([{"model":name,**experiment.score(y,p)} for name,p in predictions.items()]).sort_values(
        "pearson_r",ascending=False)
    ranking.to_csv(OUT/"test_scores.csv",index=False)
    e.TEST[e.old.KEYS+[experiment.LABEL]].assign(**predictions).to_csv(
        OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    print(ranking.round(6).to_string(index=False),flush=True)
    print("UNFOLDED COMPLETE",flush=True)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=="validation":
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(fit_split,range(3)))
        select()
    elif sys.argv[1]=="test":
        assert (OUT/"selection.json").is_file()
        fit_split(-1)
        score_test()
