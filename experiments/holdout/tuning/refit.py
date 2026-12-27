"""Refit locked configurations on the full training sample and make holdout predictions."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from hashlib import sha256
import json
import joblib
import numpy as np
import pandas as pd
from search import OUT, HOLD, PREV, old, base, FAMILIES, model_for, fit, encode, write_json

def frozen_choices():
    choices=json.loads((OUT/"selected.json").read_text())
    assert choices["plan_sha256"]==sha256((OUT/"plan.json").read_bytes()).hexdigest()
    assert set(choices["models"])==set(FAMILIES)
    return choices

def processed_table(rows,name):
    frame=old.featurize(rows)
    if name=="GBRT":
        frame=frame.assign(parse_flag_donor=0,parse_flag_acceptor=0)
    return frame

def fit_encoder(train,name):
    frame=processed_table(train,name)
    bits=[c for c in frame if c.startswith(("Donor_fp_", "Acceptor_fp_"))]
    vary=frame[bits].max(axis=0).ne(frame[bits].min(axis=0))
    columns=[c for c in frame if c not in vary or vary[c]]
    table=frame[columns]
    encoder={"columns":columns, "categories":{}, "transformer":None}
    if name=="LightGBM":
        encoder["categories"]={c:sorted(table[c].unique()) for c in base.CATEGORICAL}
    elif name!="CatBoost":
        encoder["transformer"]=old.strict_models.preprocess(columns).fit(table)
    return encoder

def transform(rows,name,encoder):
    frame=processed_table(rows,name)[encoder["columns"]].copy()
    for column,levels in encoder["categories"].items():
        values=frame[column].where(frame[column].isin(levels))
        frame[column]=pd.Categorical(values,categories=levels)
    if encoder["transformer"] is None:
        return frame
    array=encoder["transformer"].transform(frame)
    if name in ("Ridge","ElasticNet"):
        return array
    return array.astype(np.float32)

def train_one(name):
    choices=frozen_choices()
    train,test=old.read_frames()
    y=train[base.LABEL].to_numpy(dtype=float)
    params=choices["models"][name]["parameters"]
    enc=fit_encoder(train,name)
    x=transform(train,name,enc)
    z=transform(test,name,enc)
    # Match the numeric precision and column conventions used during search.
    kind={"ExtraTrees":"XGBoost","Ridge":"ElasticNet"}.get(name,name)
    ref_x,ref_z=encode(old.featurize(train),old.featurize(test),kind)
    if isinstance(x,np.ndarray):
        np.testing.assert_allclose(x,ref_x,rtol=0,atol=0)
        np.testing.assert_allclose(z,ref_z,rtol=0,atol=0)
    else:
        assert x.equals(ref_x) and z.equals(ref_z)
    del ref_x,ref_z
    model=model_for(name,params)
    fit(model,name,x,y)
    pred=np.asarray(model.predict(z),dtype=float).reshape(-1)
    assert pred.shape==(1254,) and np.isfinite(pred).all()
    saved={"name":name,"model":model,"encoder":enc,"input_columns":old.INPUTS,
           "selection_hash":sha256((OUT/"selected.json").read_bytes()).hexdigest()}
    path=OUT/"models"/(name+".joblib")
    tmp=path.with_suffix(".tmp")
    joblib.dump(saved,tmp,compress=2)
    restored=joblib.load(tmp)
    restored_pred=restored["model"].predict(transform(test,name,restored["encoder"]))
    np.testing.assert_allclose(pred,np.asarray(restored_pred).reshape(-1),rtol=1e-9,atol=1e-9)
    tmp.replace(path)
    return name,pred

def main():
    choices=frozen_choices()
    (OUT/"models").mkdir(exist_ok=True)
    results={}
    with ProcessPoolExecutor(max_workers=7) as pool:
        jobs={pool.submit(train_one,name):name for name in FAMILIES}
        for task in as_completed(jobs):
            name,pred=task.result()
            results[name]=pred
            print("refitted",name,flush=True)
    weights=choices["ensemble"]
    assert all(w>=0 for w in weights.values()) and abs(sum(weights.values())-1)<1e-9
    results["Blend"]=sum(results[k]*weights[k] for k in FAMILIES)
    train,test=old.read_frames()
    reference=pd.read_csv(PREV/"test_predictions.csv",encoding="utf-8-sig",keep_default_na=False)
    assert test[old.KEYS].equals(reference[old.KEYS])
    truth=test[base.LABEL].to_numpy(dtype=float)
    np.testing.assert_allclose(reference[base.LABEL],truth,rtol=0,atol=1e-12)
    preds=test[old.KEYS+[base.LABEL]].copy()
    records=[]
    for name in (*FAMILIES,"Blend"):
        preds[name]=results[name]
        previous=name if name!="Blend" else "GBRT"
        before=base.metrics(truth,reference[previous].to_numpy(dtype=float))
        after=base.metrics(truth,results[name])
        records.append({"model":name,"baseline":previous,**after,
                        "baseline_r":before["pearson_r"],"baseline_mae":before["mae_pce_pp"],
                        "change_r":after["pearson_r"]-before["pearson_r"],
                        "change_mae":after["mae_pce_pp"]-before["mae_pce_pp"]})
    preds.to_csv(OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    summary=pd.DataFrame(records).sort_values("pearson_r")
    summary.to_csv(OUT/"test_scores.csv",index=False)
    for row in summary.itertuples():
        print(f"{row.model:12s} {row.baseline_r:.6f} {row.pearson_r:.6f} {row.change_r:+.6f} {row.mae_pce_pp:.6f} {row.rmse_pce_pp:.6f} {row.r_squared:.6f}")
    print("COMPLETE",flush=True)

if __name__=="__main__":
    main()
