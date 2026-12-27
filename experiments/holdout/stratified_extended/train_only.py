"""Tune each new 80/20 training partition without looking at its outer test labels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split

from compare_more import ROOT, e, core, obtain_indices, features, metric, Y, SEEDS
from compare_stratified import BIN

RIDGE_BASE=core.CONFIGS["Reference_CDK_ridge"].copy()
SETTINGS={
 "Ridge": [180.,360.,900.],
 "LightGBM": [
   {"n_estimators":250,"learning_rate":.05,"num_leaves":24,"max_depth":5,"reg_lambda":6.,"min_child_samples":22},
   {"n_estimators":450,"learning_rate":.035,"num_leaves":36,"max_depth":7,"reg_lambda":10.,"min_child_samples":15},
 ],
 "CatBoost": [
   {"iterations":400,"depth":5,"learning_rate":.05,"l2_leaf_reg":5},
   {"iterations":650,"depth":7,"learning_rate":.045,"l2_leaf_reg":8},
 ],
}
def predict(family,params,ab,train,test):
    a,b=ab
    if family=="Ridge":
        cfg={**RIDGE_BASE,"alpha":params}
        return core.predict(train,test,a,b,cfg)
    if family=="LightGBM":
        from lightgbm import LGBMRegressor
        reg=LGBMRegressor(**params,n_jobs=2,verbosity=-1,random_state=42,
                          deterministic=True,force_col_wise=True,colsample_bytree=.45)
    else:
        from catboost import CatBoostRegressor
        reg=CatBoostRegressor(**params,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False,
                              rsm=.45)
    cfg={"view":"cdk8","method":"direct","params":{}}
    x,z,_,_=e.matrices(train,test,family,cfg)
    e.fit(reg,family,x,train.y)
    return np.asarray(reg.predict(z),dtype=float).reshape(-1)

def run(seed):
    a,b=obtain_indices(seed)
    i,j=train_test_split(a,test_size=.20,stratify=BIN.codes[a],random_state=seed+209)
    i,j=np.sort(i),np.sort(j)
    assert not np.intersect1d(np.r_[i,j],b).size
    assert np.array_equal(np.sort(np.r_[i,j]),a)
    inner_train,inner_val=features(i,j)
    outer_train,outer_test=features(a,b)
    n=[]
    p=[]
    choices={}
    for family,all_params in SETTINGS.items():
        estimates=[predict(family,param,(i,j),inner_train,inner_val) for param in all_params]
        rank=[pearsonr(Y[j],v).statistic for v in estimates]
        chosen=int(np.argmax(rank))
        choices[family]={"choice":all_params[chosen],"train_validation_r":float(rank[chosen]),
                         "all_r":list(map(float,rank))}
        n.append(estimates[chosen])
        p.append(predict(family,all_params[chosen],(a,b),outer_train,outer_test))
    weights=e.learn_weights(np.column_stack(n),Y[j],.01)
    p.append(np.column_stack(p)@weights)
    truth=Y[b]
    names=[*SETTINGS,"Train_only_blend"]
    config={"inner_train_size":len(i),"inner_validation_size":len(j),"choices":choices,
            "weights":dict(zip(SETTINGS,map(float,weights)))}
    (ROOT/f"train_only_selection_{seed}.json").write_text(json.dumps(config,indent=2))
    e.DATA.iloc[b][e.old.KEYS+[e.base.LABEL]].assign(**dict(zip(names,p))).to_csv(
        ROOT/f"train_only_test_predictions_{seed}.csv",index=False,encoding="utf-8-sig")
    result=[dict(seed=seed,model=n,**metric(truth,v)) for n,v in zip(names,p)]
    print("DONE",seed,{key:round(row["pearson_r"],5) for key,row in zip(names,result)},flush=True)
    return result

if __name__=="__main__":
    core.prepare_data()
    with ProcessPoolExecutor(max_workers=5) as pool:
        result=sum(pool.map(run,SEEDS),[])
    score=pd.DataFrame(result)
    score.to_csv(ROOT/"train_only_scores_by_seed.csv",index=False)
    summary=score.groupby("model").agg(mean_r=("pearson_r","mean"),sd_r=("pearson_r","std"),
                  min_r=("pearson_r","min"),max_r=("pearson_r","max"),mean_mae=("mae_pce_pp","mean"))
    summary.to_csv(ROOT/"train_only_summary.csv")
    print(summary.round(6).to_string(),flush=True)
    print("TRAIN ONLY COMPLETE",flush=True)
