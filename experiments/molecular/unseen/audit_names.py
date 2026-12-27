from pathlib import Path
import numpy as np,pandas as pd,re,unicodedata
D=pd.read_csv('assignment.csv')
z=pd.read_csv('canonical.csv',keep_default_na=False)
d=np.load('locked.npz')
frames=[]
for fn,n in [('normalized','OPV_database_b02_renormalized.xlsx'),('recent','2025.1-2026.7终.xlsx')]:
    a=pd.read_excel('../data/'+fn+'.xlsx',keep_default_na=False,usecols=['Donor','Acceptor'])
    a['source_workbook']=n;a['source_excel_row']=np.arange(len(a))+2
    frames.append(a)
labels=D.merge(pd.concat(frames,ignore_index=True),on=['source_workbook','source_excel_row'],how='left',validate='1:1')
assert labels.sample_id.equals(D.sample_id)
def normalize(v):
    return ''.join(unicodedata.normalize("NFKC",str(v)).strip().casefold().split())
raw=labels[['Donor','Acceptor']].copy()
normalized=raw.apply(lambda col:col.map(normalize))
normalized.to_csv('name_index.csv',index=False)
for x in [raw,normalized]:
 def both(t):
    a=x.iloc[d[t]].values.ravel()
    return pd.Series(a).value_counts()
 f=both('a');g=both('b');o=pd.concat([f,g],axis=1).dropna();o.columns=['train','test']
 print('overlap names',len(o),'test rows',x.iloc[d['b']].isin(o.index).any(axis=1).sum())
 print('Top',[str(k)[:35]+' '+str(int(r.train))+'/'+str(int(r.test)) for k,r in o.sort_values('test',ascending=False).head(20).iterrows()])
print('unique',normalized.nunique().to_dict(),'empty',normalized.eq('').sum().to_dict())
