"""Compare regressors using only the agreed SMILES, polymer flags and nine process fields."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVR

import improve
import train as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "baselines"
BASELINE = ROOT / "pooled"
INDEX = ["sample_id", "source_workbook", "source_excel_row", "doi_group"]
SMILES = ["Donor_smiles", "Acceptor_smiles"]
INPUTS = SMILES + base.POLYMER + base.PROCESS_NUMERIC + base.CATEGORICAL + ["Spin_coating_rate_rpm"]
BASELINES = ["Ridge", "GBRT", "ExtraTrees", "XGBoost", "CatBoost"]
ADDITIONS = ["ElasticNet", "PLSRegression", "LinearSVR", "HistGBR", "RandomForest", "CatBoost_depth7",
             "LightGBM", "LightGBM_regularized"]
SEED = base.SEED


def load_data():
    original = pd.read_csv(BASELINE / "combined_data.csv", encoding="utf-8-sig",
                           keep_default_na=False, usecols=INDEX + [base.LABEL] + INPUTS)
    ref = pd.read_csv(BASELINE / "predictions_oof.csv", encoding="utf-8-sig",
                      usecols=INDEX + [base.LABEL, "fold"] + BASELINES)
    y = pd.to_numeric(original[base.LABEL], errors="coerce")
    data = original.loc[np.isfinite(y)].reset_index(drop=True)
    y = y.loc[np.isfinite(y)].to_numpy(dtype=np.float64)
    if len(data) != 7302 or len(ref) != 7302 or data.doi_group.nunique() != 676:
        raise ValueError("The labeled data do not match the benchmark")
    if not data[INDEX].equals(ref[INDEX]) or not np.allclose(y, ref[base.LABEL], rtol=0, atol=1e-10):
        raise ValueError("The source rows do not match the saved folds")
    assignment = ref.fold.to_numpy()
    if set(assignment) != set(range(1,6)) or (ref.groupby("doi_group").fold.nunique() != 1).any():
        raise ValueError("Invalid frozen DOI groups")
    folds = [(np.flatnonzero(assignment != i), np.flatnonzero(assignment == i)) for i in range(1,6)]
    process, molecule, identities, _ = base.featurize(data[INPUTS])
    if identities.isna().any().any():
        raise ValueError("Unexpected missing or invalid molecule SMILES")
    # The two parse-failure indicators were constant zero in the comparison.
    molecule = molecule.drop(columns=["Donor_fp_missing","Acceptor_fp_missing"])
    x = pd.concat([process,molecule],axis=1)
    return x, y, ref, folds


def regressor(name):
    if name.startswith("LightGBM"):
        from lightgbm import LGBMRegressor
        regular = name.endswith("regularized")
        return LGBMRegressor(
            objective="regression", n_estimators=850 if regular else 720,
            learning_rate=0.035 if regular else 0.045,
            num_leaves=15 if regular else 31, max_depth=6 if regular else 8,
            min_child_samples=22 if regular else 15,
            reg_lambda=7.0 if regular else 3.0, reg_alpha=0.3 if regular else 0.1,
            subsample=0.87, subsample_freq=1, colsample_bytree=0.65,
            max_bin=63, force_col_wise=True, verbosity=-1, random_state=SEED, n_jobs=5,
        )
    models = {
        "ElasticNet": ElasticNet(alpha=0.025,l1_ratio=0.25,max_iter=10000),
        "PLSRegression": PLSRegression(n_components=24,scale=False),
        "LinearSVR": LinearSVR(C=0.05,epsilon=0.3,loss="squared_epsilon_insensitive",
                               dual="auto",max_iter=7500,random_state=SEED),
        "HistGBR": HistGradientBoostingRegressor(
            max_iter=390,learning_rate=0.06,max_leaf_nodes=23,l2_regularization=2,
            max_bins=63,max_features=0.6,min_samples_leaf=14,early_stopping=False,random_state=SEED,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=220,max_depth=20,max_features=0.24,min_samples_leaf=2,
            n_jobs=6,random_state=SEED,
        ),
    }
    if name == "CatBoost_depth7":
        model = base.model_for("CatBoost")
        return model.set_params(iterations=900,depth=7,learning_rate=0.05)
    return models[name]


def preprocess(columns):
    categories = [col for col in base.CATEGORICAL if col in columns]
    fingerprints = [col for col in columns if col.startswith(("Donor_fp_", "Acceptor_fp_"))]
    continuous = [col for col in columns if col not in categories and col not in fingerprints]
    return ColumnTransformer([
        ("numeric",make_pipeline(SimpleImputer(strategy="median",add_indicator=True,
                                                keep_empty_features=True),StandardScaler()),continuous),
        ("categorical",OneHotEncoder(handle_unknown="ignore",min_frequency=3,sparse_output=False),categories),
        ("fingerprint","passthrough",fingerprints),
    ])


def evaluate(name,x,y,folds):
    start=time.monotonic()
    out=np.full(len(y),np.nan)
    print("START",name,flush=True)
    for fold,(tr,va) in enumerate(folds,start=1):
        train,valid=x.iloc[tr].copy(),x.iloc[va].copy()
        model=regressor(name)
        if name.startswith("LightGBM"):
            for col in base.CATEGORICAL:
                levels=sorted(train[col].unique())
                train[col]=pd.Categorical(train[col],categories=levels)
                valid[col]=pd.Categorical(valid[col],categories=levels)
            model.fit(train,y[tr],categorical_feature=base.CATEGORICAL)
            prediction=model.predict(valid)
        elif name=="CatBoost_depth7":
            model.fit(train,y[tr],cat_features=base.CATEGORICAL)
            prediction=model.predict(valid)
        else:
            converter=preprocess(train.columns)
            x0=converter.fit_transform(train)
            x1=converter.transform(valid)
            model.fit(x0,y[tr])
            prediction=model.predict(x1)
        out[va]=np.asarray(prediction).reshape(-1)
    if not np.isfinite(out).all():
        raise ValueError(f"Invalid OOF prediction for {name}")
    print("FIT_COMPLETE",name,round(time.monotonic()-start,1),flush=True)
    return out


def summarize(ref,y,models,folds):
    doi=ref.doi_group.to_numpy()
    scores,per_fold=[],[]
    for name,p in models.items():
        low,high=base.bootstrap_pearson_by_doi(y,p,doi)
        scores.append({
            "model":name,"source":"earlier_baseline" if name in BASELINES else "new_run",
            **base.metrics(y,p),"ci_low":low,"ci_high":high,
        })
        for i,(_,va) in enumerate(folds,start=1):
            per_fold.append({"model":name,"fold":i,**base.metrics(y[va],p[va])})
    scores=pd.DataFrame(scores).sort_values("pearson_r",ascending=False)
    scores.to_csv(OUT/"scores.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(per_fold).to_csv(OUT/"scores_each_fold.csv",index=False,encoding="utf-8-sig")
    preds=ref[INDEX+[base.LABEL,"fold"]].assign(**models)
    preds.to_csv(OUT/"predictions_oof.csv",index=False,encoding="utf-8-sig")
    paired=improve.bootstrap_differences(y,doi,models,"CatBoost")
    pd.DataFrame(paired).to_csv(OUT/"paired_delta_r.csv",index=False,encoding="utf-8-sig")
    return scores


def main():
    x,y,ref,folds=load_data()
    sources=json.loads((ROOT/"dataset_sources.json").read_text(encoding="utf-8"))
    info={"source_workbooks":sources,"input_columns":INPUTS,"target":base.LABEL,"n":len(y),
          "model_features":x.shape[1],"doi_groups":ref.doi_group.nunique(),"baseline_folds":"pooled/predictions_oof.csv",
          "added_models":ADDITIONS,"seed":SEED,"fold_preprocessing":"fit each training fold only"}
    (OUT/"metadata.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    predictions={m:ref[m].to_numpy(dtype=np.float64) for m in BASELINES}
    failed={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks={pool.submit(evaluate,m,x,y,folds):m for m in ADDITIONS}
        for task in as_completed(tasks):
            name=tasks[task]
            try:
                predicted=task.result()
            except Exception as exc:
                failed[name]=f"{type(exc).__name__}: {exc}"
                print("FAILED",name,failed[name],flush=True)
                continue
            predictions[name]=predicted
            print("SCORE",name,json.dumps(base.metrics(y,predicted)),flush=True)
    info["failed_models"]=failed
    (OUT/"metadata.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    scores=summarize(ref,y,predictions,folds)
    print(scores[["model","pearson_r","mae_pce_pp","rmse_pce_pp"]].to_string(index=False),flush=True)
    print("DONE",flush=True)


if __name__ == "__main__":
    main()
