"""Use the published-in-project 0.8985 LightGBM settings, without a tuning step."""
import time
import json
import numpy as np
import pandas as pd
from shared import OUT, ROOT, HOLD, x, bits, y, d, split_plan
from search import encode, model_for, fit

params=json.loads((HOLD/"tuning/selected.json").read_text())["models"]["LightGBM"]["parameters"]
columns=[f"{role}_fp_{k}" for role in ("Donor","Acceptor") for k in range(1024)]
frame=pd.concat([x,pd.DataFrame(bits,columns=columns)],axis=1)
assert len(frame.columns)==2061
def forward(train,test,original=False):
    a,b=frame.iloc[train].reset_index(drop=True),frame.iloc[test].reset_index(drop=True)
    # As at fabrication planning time, treat actual film thickness as unknown.
    if not original:
        b["Active_layer_thickness_nm"]=np.nan
    matrix,query=encode(a,b,"LightGBM")
    reg=model_for("LightGBM",params)
    fit(reg,"LightGBM",matrix,y[train])
    predictions=reg.predict(query)
    assert np.isfinite(predictions).all()
    return predictions,reg

if __name__=="__main__":
    prior=pd.read_csv(HOLD/"fingerprint_comparison/paired_predictions_42.csv")
    split=np.load(ROOT/"inputs_and_split.npz")
    i,j=split["a"],split["b"]
    assert prior.sample_id.equals(d.sample_id.iloc[j].reset_index(drop=True))
    p,reg=forward(i,j,True)
    diff=np.max(np.abs(p-prior.LightGBM_Morgan.to_numpy()))
    check={"r":float(np.corrcoef(y[j],p)[0,1]),"max_abs":float(diff),"params":reg.get_params()}
    (OUT/"forward_audit.json").write_text(json.dumps(check,indent=2))
    print("replication",check["r"],diff,flush=True)
    np.testing.assert_allclose(p,prior.LightGBM_Morgan,atol=1e-9,rtol=0)
    for name,train,test in split_plan():
        start=time.monotonic()
        p,reg=forward(train,test)
        with (OUT/f"forward_{name}.part").open("wb") as handle:
            np.savez_compressed(handle,train=train,test=test,prediction=p)
        (OUT/f"forward_{name}.part").replace(OUT/f"forward_{name}.npz")
        print("SCORED",name,round(time.monotonic()-start,2),flush=True)
