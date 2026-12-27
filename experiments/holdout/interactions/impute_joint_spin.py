"""Predict missing process entries from other approved columns, within each training partition."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score
from lightgbm import LGBMRegressor

import compare_interactions as ref
e=ref.e
base=e.base
OUT=ref.OUT/"imputation_joint_spin"
PREDICTORS=(
    "DA_ratio_num","Additive_ratio_vol_percent","Blend_concentration_mg_ml","Active_layer_thickness_nm",
    "Annealing_temperature_c","Annealing_time_min","Spin_first_rpm","Spin_last_rpm","Spin_stage_count",
)
MODELS={
    "Ridge_imputed":{"family":"RidgeID","view":"morgan+cdk8","method":"ridge","encoding":"poly",
                    "balance":True,"params":{"alpha":350,"scale":9}},
    "Ridge_blended_imputation":{"family":"RidgeID","view":"morgan+cdk8","method":"ridge","encoding":"poly",
                                "balance":True,"params":{"alpha":350,"scale":9}},
    "LightGBM_imputed":{"family":"LightGBM","view":"count3","method":"direct","balance":True,"params":{}},
    "LightGBM_imputed_aux":{"family":"LightGBM","view":"count3","method":"direct","balance":True,"params":{}},
    "XGBoost_imputed":{"family":"XGBoost","view":"morgan","method":"direct","balance":True,"params":{}},
}
def train_imputers(train,test):
    frame=train.process.copy()
    held=test.process.copy()
    parts=[train.flags]
    next_parts=[test.flags]
    for role in ("Donor","Acceptor"):
        a=train.views["morgan"].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        b=test.views["morgan"].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        svd=TruncatedSVD(n_components=20,n_iter=6,random_state=42)
        columns=[f"{role}_{i}" for i in range(20)]
        parts.append(pd.DataFrame(svd.fit_transform(a),columns=columns))
        next_parts.append(pd.DataFrame(svd.transform(b),columns=columns))
    first=pd.concat([frame,*parts],axis=1)
    later=pd.concat([held,*next_parts],axis=1)
    for c in base.CATEGORICAL:
        levels=sorted(first[c].unique())
        first[c]=pd.Categorical(first[c],categories=levels)
        later[c]=pd.Categorical(later[c].where(later[c].isin(levels)),categories=levels)
    prediction_a={}
    prediction_b={}
    for c in PREDICTORS:
        # Spin stages are jointly absent in the rows that require these imputations.
        exclude={x for x in PREDICTORS if x.startswith("Spin_")} if c.startswith("Spin_") else {c}
        columns=[x for x in first if x not in exclude]
        present=frame[c].notna()
        actual=frame.loc[present,c].to_numpy()
        assert len(actual)>200 and np.min(actual)>=0
        model=LGBMRegressor(objective="regression_l1",n_estimators=120,num_leaves=12,min_child_samples=35,
                            learning_rate=.055,colsample_bytree=.8,reg_lambda=6.0,random_state=42,
                            deterministic=True,force_col_wise=True,n_jobs=2,verbosity=-1)
        model.fit(first.loc[present,columns],np.log1p(actual),categorical_feature=base.CATEGORICAL)
        cap=np.max(actual)
        a=np.zeros(len(frame))
        b=np.zeros(len(held))
        missing=~present.to_numpy()
        unknown=held[c].isna().to_numpy()
        a[missing]=np.clip(np.expm1(model.predict(first.loc[missing,columns])),0,cap)
        b[unknown]=np.clip(np.expm1(model.predict(later.loc[unknown,columns])),0,cap)
        prediction_a[c]=a
        prediction_b[c]=b
    for frame in (prediction_a,prediction_b):
        one_stage=np.rint(frame["Spin_stage_count"])==1
        frame["Spin_stage_count"]=np.rint(frame["Spin_stage_count"])
        frame["Spin_last_rpm"][one_stage]=frame["Spin_first_rpm"][one_stage]
    return (pd.DataFrame(prediction_a),pd.DataFrame(prediction_b))

def replace_fields(fit,other,existing,imputed,method):
    changed=existing.copy()
    for column in PREDICTORS:
        missing=existing[column].isna()
        if method=="LightGBM_imputed_aux":
            changed["Conditional_"+column]=np.where(missing,imputed[column],existing[column])
        else:
            fill=imputed[column]
            if method=="Ridge_blended_imputation":
                fill=.5*(fill+fit[column].median())
            changed[column]=existing[column].where(~missing,fill)
        changed["Missing_"+column]=missing.astype(float)
        assert changed.loc[~missing,column].equals(existing.loc[~missing,column])
    return e.Features(changed,other.flags,other.identities,other.doi,other.views,other.y)

def chunk(block):
    if block>=0:
        a=np.flatnonzero(e.BLOCK!=block)
        b=np.flatnonzero(e.BLOCK==block)
    else:
        a=np.arange(e.N)
        b=np.arange(e.N,e.N+len(e.TEST))
    train,test=e.SET.slice(a),e.SET.slice(b)
    assert set(train.doi).isdisjoint(test.doi)
    estimated=train_imputers(train,test)
    result={}
    for name,c in MODELS.items():
        first=replace_fields(train.process,train,train.process,estimated[0],name)
        held=replace_fields(train.process,test,test.process,estimated[1],name)
        prediction=e.predict(first,held,c)
        assert prediction.shape==(len(b),) and np.isfinite(prediction).all()
        result[name]=prediction
        print("finished imputation",name,block,flush=True)
    (OUT/"folds").mkdir(exist_ok=True)
    np.savez(OUT/"folds"/f"{block}.npz",**result)
    return result

def main():
    OUT.mkdir(exist_ok=True)
    train_scores=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        validations=list(pool.map(chunk,range(3)))
    t=e.SET.y[:e.N]
    for name in MODELS:
        value=np.mean([pearsonr(t[e.BLOCK==b],validations[b][name]).statistic for b in range(3)])
        train_scores.append((value,name))
    train_scores.sort(reverse=True)
    print("INTERNAL VALIDATION",train_scores,flush=True)
    plan={"validation_r":train_scores,"parameters":MODELS,"test_set":"fixed DOI holdout",
          "numeric_fields":PREDICTORS,"selected":train_scores[0][1]}
    (OUT/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    predictions=chunk(-1)
    prior=pd.read_csv(ref.PREVIOUS/"test_predictions.csv",encoding="utf-8-sig")
    truth=e.TEST[ref.LABEL].to_numpy()
    assert e.TEST.sample_id.equals(prior.sample_id)
    predictions["Fixed_average_with_previous_best"]=(predictions[plan["selected"]]+prior.New_and_prior_blend.to_numpy())/2
    records=[]
    for name,p in predictions.items():
        records.append(dict(model=name,n=len(truth),pearson_r=pearsonr(truth,p).statistic,
                            mae_pce_pp=mean_absolute_error(truth,p),rmse_pce_pp=root_mean_squared_error(truth,p),
                            r_squared=r2_score(truth,p)))
    table=pd.DataFrame(records).sort_values("pearson_r",ascending=False)
    table.to_csv(OUT/"test_scores.csv",index=False)
    e.TEST[e.old.KEYS+[ref.LABEL]].assign(**predictions).to_csv(OUT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    print(table.to_string(index=False),flush=True)
    print("IMPUTATION COMPLETE",flush=True)

if __name__=="__main__":
    main()
