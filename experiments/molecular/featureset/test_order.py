import numpy as np
import time
import features as f
from sklearn.ensemble import ExtraTreesRegressor
x=f.outer_blocks()
keys=f.feature_names(("Morgan","","none"))
fit,q=(np.column_stack([x[s][t] for s in keys]) for t in (0,1))
params=f.extra_trees_params() | {"n_jobs":1}
start=time.monotonic()
model=ExtraTreesRegressor(**params).fit(np.asfortranarray(fit,dtype=np.float32),f.TRAIN["y"][f.A])
p=model.predict(q)
print("Fortran sec", time.monotonic()-start, "max_abs",np.max(np.abs(p-np.load("../morgan_predictions.npy"))))
