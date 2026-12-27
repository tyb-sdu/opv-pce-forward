"""Single fixed DOI holdout. Model choices use only the development records."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import json
import sys
import time
import warnings
import traceback

import numpy as np
import pandas as pd
import sklearn
import catboost
import lightgbm
import xgboost
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, ElasticNet
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

OUT = Path(__file__).resolve().parent
HOLD = OUT.parent
PROJECT = HOLD.parent
sys.path.insert(0, str(PROJECT))
import train as base
import strict_models

SEED = 42
VALIDATION_SEED = 20261215
KEYS = ["sample_id", "source_workbook", "source_excel_row", "doi_group"]
META = json.loads((HOLD / "metadata.json").read_text(encoding="utf-8"))
INPUTS = META["input_columns"]
SOURCE = PROJECT / META["source"]
assert set(INPUTS) == set(strict_models.INPUTS) and len(INPUTS) == 13
assert base.LABEL == META["target"]
CONFIGS = {
    "RandomForest": [
        dict(n_estimators=220, max_features=0.24, max_depth=20, min_samples_leaf=2),
        dict(n_estimators=240, max_features=0.10, max_depth=None, min_samples_leaf=1),
        dict(n_estimators=230, max_features=0.16, max_depth=16, min_samples_leaf=4),
    ],
    "ExtraTrees": [
        dict(n_estimators=320, max_features=0.50, min_samples_leaf=2),
        dict(n_estimators=300, max_features=0.15, min_samples_leaf=1),
        dict(n_estimators=280, max_features=0.26, min_samples_leaf=4),
    ],
    "CatBoost": [
        dict(iterations=650, depth=6, learning_rate=0.06, l2_leaf_reg=3),
        dict(iterations=900, depth=7, learning_rate=0.05, l2_leaf_reg=3),
        dict(iterations=720, depth=6, learning_rate=0.045, l2_leaf_reg=8),
    ],
    "LightGBM": [
        dict(n_estimators=850, learning_rate=0.035, num_leaves=15, max_depth=6,
             min_child_samples=22, reg_lambda=7, reg_alpha=0.3),
        dict(n_estimators=720, learning_rate=0.045, num_leaves=31, max_depth=8,
             min_child_samples=15, reg_lambda=3, reg_alpha=0.1),
        dict(n_estimators=530, learning_rate=0.05, num_leaves=12, max_depth=5,
             min_child_samples=28, reg_lambda=12, reg_alpha=0.5),
    ],
    "XGBoost": [
        dict(n_estimators=520, learning_rate=0.045, max_depth=5, min_child_weight=4, reg_lambda=4),
        dict(n_estimators=600, learning_rate=0.04, max_depth=4, min_child_weight=10, reg_lambda=10),
        dict(n_estimators=410, learning_rate=0.05, max_depth=7, min_child_weight=6, reg_lambda=8),
    ],
    "HistGBR": [
        dict(max_iter=390, learning_rate=0.06, max_leaf_nodes=23, l2_regularization=2,
             min_samples_leaf=14, max_features=0.6),
        dict(max_iter=320, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=8,
             min_samples_leaf=22, max_features=0.45),
        dict(max_iter=250, learning_rate=0.075, max_leaf_nodes=31, l2_regularization=5,
             min_samples_leaf=12, max_features=0.35),
    ],
    "MLP": [
        dict(hidden_layer_sizes=(64,), alpha=1.0, learning_rate_init=0.002),
        dict(hidden_layer_sizes=(128,32), alpha=0.2, learning_rate_init=0.001),
        dict(hidden_layer_sizes=(64,16), alpha=2.0, learning_rate_init=0.002),
    ],
    "AdaBoost": [
        dict(depth=4, n_estimators=65, learning_rate=0.08),
        dict(depth=7, n_estimators=80, learning_rate=0.1),
        dict(depth=10, n_estimators=90, learning_rate=0.06),
    ],
    "ElasticNet": [
        dict(alpha=0.025, l1_ratio=0.25),
        dict(alpha=0.08, l1_ratio=0.1),
        dict(alpha=0.01, l1_ratio=0.5),
    ],
    "BayesianRidge": [dict(max_iter=500)],
}

def regressor(name, params):
    if name == "LightGBM":
        return strict_models.regressor("LightGBM_regularized").set_params(
            **params, n_jobs=3, deterministic=True)
    if name == "XGBoost":
        return base.model_for(name).set_params(**params, n_jobs=3)
    if name == "CatBoost":
        return base.model_for(name).set_params(**params, thread_count=3)
    if name == "HistGBR":
        return HistGradientBoostingRegressor(**params, max_bins=63, early_stopping=False, random_state=SEED)
    if name in ("RandomForest", "ExtraTrees"):
        cls = RandomForestRegressor if name == "RandomForest" else ExtraTreesRegressor
        return cls(**params, random_state=SEED, n_jobs=3)
    if name == "BayesianRidge":
        return BayesianRidge(**params)
    if name == "ElasticNet":
        return ElasticNet(**params, max_iter=12000)
    if name == "MLP":
        return MLPRegressor(**params, batch_size=256, max_iter=280, n_iter_no_change=12,
                            tol=0.0005, random_state=SEED)
    if name == "AdaBoost":
        tree = DecisionTreeRegressor(max_depth=params["depth"], min_samples_leaf=4,
                                     max_features=0.15, random_state=SEED)
        return AdaBoostRegressor(estimator=tree, random_state=SEED,
                                 n_estimators=params["n_estimators"], learning_rate=params["learning_rate"])
    raise KeyError(name)

def read_frames():
    raw = pd.read_csv(SOURCE, encoding="utf-8-sig", keep_default_na=False,
                      usecols=KEYS + INPUTS + [base.LABEL])
    values = pd.to_numeric(raw[base.LABEL], errors="coerce")
    data = raw.assign(**{base.LABEL:values}).loc[np.isfinite(values)].reset_index(drop=True)
    assignment = pd.read_csv(HOLD / "split_assignments.csv", encoding="utf-8-sig", keep_default_na=False)
    assert len(data)==7302 and data[KEYS].equals(assignment[KEYS]) and data.sample_id.is_unique
    train = data.loc[assignment["set"].eq("train")].reset_index(drop=True)
    test = data.loc[assignment["set"].eq("test")].reset_index(drop=True)
    assert (len(train),len(test),train.doi_group.nunique(),test.doi_group.nunique()) == (6048,1254,540,136)
    assert set(train.doi_group).isdisjoint(test.doi_group)
    return train,test

def featurize(rows):
    process,molecules,ids,_ = base.featurize(rows[INPUTS].reset_index(drop=True))
    assert not ids.isna().any().any()
    molecules = molecules.drop(columns=["Donor_fp_missing","Acceptor_fp_missing"])
    table = pd.concat([process,molecules],axis=1)
    assert table.shape==(len(rows),2061)
    return table

def matrices(train_x, other_x, name):
    bits = [c for c in train_x if c.startswith(("Donor_fp_", "Acceptor_fp_"))]
    block = train_x[bits].to_numpy()
    varying = block.min(axis=0) != block.max(axis=0)
    omit = [column for column, keep in zip(bits, varying) if not keep]
    first, second = train_x.drop(columns=omit), other_x.drop(columns=omit)
    if name == "LightGBM":
        for column in base.CATEGORICAL:
            levels = sorted(first[column].unique())
            first[column] = pd.Categorical(first[column], categories=levels)
            second[column] = pd.Categorical(second[column], categories=levels)
        return first,second
    if name == "CatBoost":
        return first,second
    converter = strict_models.preprocess(first.columns)
    if name in ("BayesianRidge", "ElasticNet"):
        return converter.fit_transform(first),converter.transform(second)
    return converter.fit_transform(first).astype(np.float32),converter.transform(second).astype(np.float32)

def fit_predict(name,params,x,y,other):
    model = regressor(name,params)
    if name == "CatBoost":
        model.fit(x,y,cat_features=base.CATEGORICAL)
    elif name == "LightGBM":
        model.fit(x,y,categorical_feature=base.CATEGORICAL)
    elif name == "MLP":
        model.fit(x,((y-y.mean())/y.std()).astype(np.float32))
    else:
        model.fit(x,y)
    prediction = np.asarray(model.predict(other),dtype=float).reshape(-1)
    if name=="MLP":
        prediction = prediction*y.std()+y.mean()
    assert prediction.shape==(len(other),) and np.isfinite(prediction).all()
    return prediction

def fit_family(name):
    start=time.monotonic()
    train,test=read_frames()
    mask=pd.read_csv(OUT/"development_split.csv")
    assert mask.sample_id.tolist()==train.sample_id.tolist()
    a=mask["subset"].eq("fit").to_numpy()
    b=~a
    x=featurize(train)
    y=train[base.LABEL].to_numpy(dtype=float)
    options=CONFIGS[name]
    logs=[]
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        if len(options)>1:
            dev_x,valid_x=matrices(x.loc[a],x.loc[b],name)
            for i,params in enumerate(options, start=1):
                predicted=fit_predict(name,params,dev_x,y[a],valid_x)
                scores=base.metrics(y[b],predicted)
                logs.append({"option":i,"parameters":params,**scores})
                print("validation",name,i,round(scores["pearson_r"],5),flush=True)
            best=max(logs,key=lambda record:(record["pearson_r"],-record["mae_pce_pp"]))
            chosen=best["parameters"]
            del dev_x, valid_x
        else:
            chosen=options[0]
        full,held=matrices(x,featurize(test),name)
        final=fit_predict(name,chosen,full,y,held)
        result={"name":name,"selected":chosen,"validation":logs,
                "warnings":sorted(set(str(note.message)[:240] for note in notes)),
                "seconds":round(time.monotonic()-start,2)}
    (OUT/f"{name}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame({"sample_id":test.sample_id,name:final}).to_csv(OUT/f"{name}.csv",index=False)
    print("fitted",name,result["seconds"], "warnings",len(result["warnings"]),flush=True)

def prepare():
    assert sha256(SOURCE.read_bytes()).hexdigest()==META["source_sha256"]
    train,test=read_frames()
    splitter=GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=VALIDATION_SEED)
    fit,valid=next(splitter.split(train, groups=train.doi_group))
    assert set(train.doi_group.iloc[fit]).isdisjoint(train.doi_group.iloc[valid])
    assignment=train[KEYS].copy()
    assignment["subset"]="fit"
    assignment.loc[valid,"subset"]="validation"
    assignment.to_csv(OUT/"development_split.csv",index=False,encoding="utf-8-sig")
    metadata={"configuration_grid":CONFIGS,"random_seed":SEED,"validation_seed":VALIDATION_SEED,
              "source_sha256":META["source_sha256"],"input_columns":INPUTS,
              "original_split_sha256":sha256((HOLD/"split_assignments.csv").read_bytes()).hexdigest(),
              "validation_criterion":"highest Pearson r with MAE tie-break", "fit_n":len(fit),
              "validation_n":len(valid),"full_train_n":len(train),"test_n":len(test),
              "sklearn":sklearn.__version__,"lightgbm":lightgbm.__version__,
              "xgboost":xgboost.__version__,"catboost":catboost.__version__}
    (OUT/"experiment.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("fit validation full train test", len(fit),len(valid),len(train),len(test),flush=True)

def evaluate():
    train, test = read_frames()
    predictions = pd.read_csv(HOLD/"test_predictions.csv", encoding="utf-8-sig",keep_default_na=False)
    assert predictions[KEYS].equals(test[KEYS])
    truth = test[base.LABEL].to_numpy(dtype=float)
    assert np.allclose(predictions[base.LABEL],truth,rtol=0,atol=1e-12)
    for name in CONFIGS:
        frame=pd.read_csv(OUT/f"{name}.csv")
        assert frame.sample_id.equals(predictions.sample_id)
        predictions[name]=frame[name]
    scores=[]
    ref=json.loads((HOLD/"test_scores.json").read_text())
    for name in ["Ridge","GBRT",*CONFIGS]:
        prediction=predictions[name].to_numpy()
        assert np.isfinite(prediction).all()
        score=base.metrics(truth,prediction)
        if name in ref:
            assert all(np.isclose(v,ref[name][k],rtol=0,atol=1e-10) for k,v in score.items())
        scores.append({"model":name, **score})
    rank=pd.DataFrame(scores).sort_values("pearson_r")
    rank.to_csv(OUT/"test_scores.csv",index=False)
    predictions.to_csv(OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    for row in rank.itertuples():
        print(f"{row.model:15s} {row.n} {row.pearson_r:.6f} {row.mae_pce_pp:.6f} {row.rmse_pce_pp:.6f} {row.r_squared:.6f}",flush=True)

if __name__=="__main__":
    if len(sys.argv)==1:
        prepare()
    families=sys.argv[1:] or list(CONFIGS)
    failures=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        tasks={pool.submit(fit_family, name):name for name in families}
        for task in as_completed(tasks):
            try:
                task.result()
            except Exception:
                failures.append(tasks[task])
                traceback.print_exc()
    if failures:
        raise RuntimeError(f"failed {failures}")
    evaluate()
    print("COMPLETE",flush=True)
