from pathlib import Path
import pandas as pd,numpy as np,json
s=pd.read_csv('trial_assignment.csv')
y=np.load('labels.npz')['y']
strata=np.load('labels.npz')['strata']
z=pd.read_csv('canonical.csv',keep_default_na=False)
mol=s[['donor_key','acceptor_key']].copy()
held=np.atleast_1d(np.loadtxt('chosen_nodes.txt',dtype=int))
test=mol.isin(held).all(axis=1).to_numpy()
train=(~mol.isin(held).any(axis=1)&~s.doi_group.isin(s.doi_group[test])).to_numpy()
omit=~(train|test)
a,b,u=[np.flatnonzero(v) for v in [train,test,omit]]
assert not set(mol.iloc[a].values.ravel()) & set(mol.iloc[b].values.ravel())
assert not set(z.iloc[a].values.ravel()) & set(z.iloc[b].values.ravel())
assert not set(s.doi_group.iloc[a]) & set(s.doi_group.iloc[b])
assert 0<=4*len(b)-len(a)<=4
assert np.array_equal(np.sort(np.r_[a,b,u]),np.arange(7302))
summ={}
for name,ind in [('train',a),('test',b),('excluded',u)]:
    summ[name]=dict(n=len(ind),D=z.iloc[ind].Donor.nunique(),A=z.iloc[ind].Acceptor.nunique(),pairs=len(z.iloc[ind].drop_duplicates()),papers=s.iloc[ind].doi_group.nunique(),bins=np.bincount(strata[ind],minlength=10).tolist(),sources=s.iloc[ind].source_workbook.value_counts().to_dict(),mean=float(y[ind].mean()),std=float(y[ind].std()))
summ['layout_seed']=42
summ['overlap']={'structure':0,'ignoring_stereo':0,'doi':0}
old=np.load('../inputs_and_split.npz')
summ['n_old_test_without_any_seen_molecule']=int((~z.iloc[old['b']].isin(set(z.iloc[old['a']].values.ravel())).any(axis=1)).sum())
summ['retained_fraction']=float((len(a)+len(b))/len(s))
summ['drop_mixed']=int((mol.isin(held).sum(axis=1)==1).sum())
summ['drop_doi']=len(u)-summ['drop_mixed']
print(json.dumps(summ,ensure_ascii=False),flush=True)
assert not Path('protocol.json').exists()

s['set']=np.where(train,'train',np.where(test,'test','excluded'))

s['excluded_reason']=np.where(omit,np.where(mol.isin(held).sum(axis=1)==1,'mixed_pair','test_publication'),'')
s.to_csv('assignment.csv',encoding='utf-8-sig',index=False)
Path('split.json').write_text(json.dumps(summ,ensure_ascii=False,indent=2))
np.savez_compressed('locked.npz',a=a,b=b,u=u)
