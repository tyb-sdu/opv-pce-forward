from pathlib import Path
import json,sys
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
sys.path.insert(0,str(Path.cwd().parent))
import prepare as p
ind=np.load('locked.npz')
a,b=ind['a'],ind['b']
y=np.load('labels.npz')['y']
mol=pd.read_csv('canonical.csv',keep_default_na=False)
s=pd.read_csv('assignment.csv')
assert not set(mol.iloc[a].values.ravel())&set(mol.iloc[b].values.ravel())
assert not set(s.doi_group.iloc[a])&set(s.doi_group.iloc[b])
f=np.load('morgan.npy')
keep=np.ptp(f[a],axis=0)>0
x=pd.read_pickle('context.pkl')
ct,cv=p.fit_context(x,a,b)
fit=np.column_stack([ct,f[a][:,keep]])
test=np.column_stack([cv,f[b][:,keep]])
reg=ExtraTreesRegressor(**p.extra_trees_params()).fit(fit,y[a])
pred=reg.predict(test)
out=s.iloc[b].reset_index(drop=True).copy()
assert out.set.eq('test').all()
out['pce']=y[b]
out['predicted']=pred
folder=Path('Morgan');folder.mkdir(exist_ok=True)
out.to_csv(folder/'test.csv',index=False,encoding='utf-8-sig')
result=dict(dim=1024,joined=2048,varying=int(keep.sum()),features=int(reg.n_features_in_),**p.scores(y[b],pred),rmse=float(np.mean((y[b]-pred)**2)**.5),r2=float(r2_score(y[b],pred)))
joblib.dump(dict(model=reg,embedding_columns_used=keep,context_transformer=p.strict_models.preprocess(x.columns).fit(x.iloc[a])),folder/'model_extra.joblib',compress=3)
(folder/'scores.json').write_text(json.dumps(result,indent=2))
print(result,flush=True)
