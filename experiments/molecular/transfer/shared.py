from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
PROJECT=ROOT.parent
HOLD=PROJECT/'holdout'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(HOLD/'tuning'))
from prepare import base, fit_context, SOURCES

def load_inputs():
    for f,_,expected in SOURCES:
        assert hashlib.sha256((ROOT/'data'/f).read_bytes()).hexdigest()==expected
    d=pd.read_csv(ROOT/'split_assignments.csv')
    z=pd.read_csv(ROOT/'canonical_smiles.csv',keep_default_na=False)
    x=pd.read_pickle(ROOT/'process_and_flags.pkl')
    more=pd.read_pickle(ROOT/'featureset/extra.pkl').drop(columns='RMS_rough_blends_nm')
    bits=np.load(ROOT/'featureset/morgan.npy')
    y=np.load(ROOT/'inputs_and_split.npz')['y']
    assert len(d)==len(z)==len(x)==len(more)==len(y)==7302
    assert d.sample_id.is_unique and bits.shape==(7302,2048)
    return d,z,x,more,bits,y

d,z,x,more,bits,y=load_inputs()
def codes(frame):
    return pd.Series(pd.factorize(pd.MultiIndex.from_frame(frame))[0])
pair=codes(z)
fixed=['ETL_material','HTL_material','Device_structure_type','ETL_thickness_nm','HTL_thickness_nm',
       'ETL_concentration_mg_ml','HTL_concentration_mg_ml','Device_area_cm2']
poly=['Is_polymer_donor','Is_polymer_acceptor']
choice=pd.concat([x.drop(columns=[*poly,'Active_layer_thickness_nm']),more.drop(columns=fixed)],axis=1)
fixed_x=pd.concat([more[fixed],x[poly]],axis=1)
device=codes(fixed_x)
mask=codes(choice.replace('__unreported__',np.nan).notna())
recipe=codes(choice)
group=codes(pd.DataFrame(dict(doi=d.doi_group,pair=pair,device=device,mask=mask)))
context=pd.concat([x.drop(columns=['Active_layer_thickness_nm']),more],axis=1)
assert context.shape==(7302,25) and pair.nunique()==1415
assert not any('RMS' in c or 'PCE' in c or 'Active_layer_thickness' in c for c in context)
def novel(i,j):
    universe=np.unique(z.iloc[i].to_numpy().ravel())
    return (~z.iloc[j].isin(universe)).sum(axis=1).to_numpy()

def split_plan():
    for k,(i,j) in enumerate(GroupKFold(n_splits=5).split(d,groups=pair)):
        train=i[~d.doi_group.iloc[i].isin(d.doi_group.iloc[j]).to_numpy()]
        yield f"pair{k}",train,j
    # One partition per role. Purge overlap in either role across each held-out block.
    def partition(series,n=3):
        counts=series.value_counts()
        allocation={}
        sizes=np.zeros(n,dtype=int)
        for name,count in counts.items():
            q=int(sizes.argmin())
            allocation[name]=q
            sizes[q]+=int(count)
        return series.map(allocation).to_numpy()
    block=partition(z.Donor)*3+partition(z.Acceptor)
    for k in range(9):
        j=np.flatnonzero(block==k)
        molecules=np.unique(z.iloc[j].to_numpy().ravel())
        keep=~z.isin(molecules).any(axis=1) & ~d.doi_group.isin(d.doi_group.iloc[j])
        i=np.flatnonzero(keep.to_numpy())
        assert np.all(novel(i,j)==2)
        yield f"both{k}",i,j

def check():
    orders={'pair':[],'both':[]}
    plan=[]
    for name,i,j in split_plan():
        assert len(i) and len(j) and not np.intersect1d(i,j).size
        assert not set(pair[i]) & set(pair[j])
        assert not set(d.doi_group.iloc[i]) & set(d.doi_group.iloc[j])
        assert not set(group[i]) & set(group[j])
        orders[name[:-1]].extend(j)
        plan.append(dict(name=name,train=len(i),test=len(j),new_counts=np.bincount(novel(i,j),minlength=3).tolist()))
        print(plan[-1],flush=True)
    for a in orders.values():
        assert np.array_equal(np.sort(a),np.arange(len(d)))
    (OUT/'partitions.json').write_text(json.dumps(plan,indent=2))
    r=pd.DataFrame(dict(group=group,recipe=recipe,pce=y,pair=pair,doi=d.doi_group)).groupby(['group','recipe']).pce.mean()
    g=r.groupby('group')
    print('Candidates',len(r),'eligible groups',[(m,int(((g.size()>=m)&(g.nunique()>1)).sum())) for m in (2,3,4,5,6)])
if __name__=='__main__':
    check()
