from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import prepare as prep
from prepare import base
assert not Path('fit.status').exists()
rows=prep.keyed_rows()
p,m,z,_=base.featurize(rows)
assert len(rows)==7302
shared=pd.concat([p,m[base.POLYMER]],axis=1)
pd.testing.assert_frame_equal(shared,pd.read_pickle(ROOT/'process_and_flags.pkl'))
np.testing.assert_array_equal(z.to_numpy(),pd.read_csv(ROOT/'canonical_smiles.csv',keep_default_na=False).to_numpy())
bits=m.filter(regex=r'^(Donor|Acceptor)_fp_\d+$').to_numpy()
assert bits.shape==(7302,2048)
np.testing.assert_array_equal(bits,np.load(ROOT/'featureset/morgan.npy'))
np.save('morgan.npy',bits)
shared.to_pickle('context.pkl')
z.to_csv('canonical.csv',index=False)
ys=rows[base.LABEL].to_numpy(float)
strata=pd.cut(ys,prep.BOUNDS,right=False).codes if not isinstance(pd.cut(ys,prep.BOUNDS,right=False),pd.Series) else pd.cut(ys,prep.BOUNDS,right=False).cat.codes.to_numpy()
np.testing.assert_array_equal(ys,np.load(ROOT/'inputs_and_split.npz')['y'])
np.savez('labels.npz',y=ys,strata=strata)
print('Sources, canonical SMILES, Morgan bits, process features, labels and row order identical',len(rows),bits.shape)
print('context columns',shared.columns.tolist())
print('constants',prep.extra_trees_params())
