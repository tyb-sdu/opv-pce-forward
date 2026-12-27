from pathlib import Path
pr=Path('../dimensions')
src=(pr/'compare.py').read_text()
src=src[:src.index('def one(')]
src=src.replace('dims=[128,64,256,300,512,1024,2048]','dims=[128,2048]')
idx=src.index('data=np.load(')
end=src.index('def metrics(')
start="""split=np.load('locked.npz')
a,b,u=split['a'],split['b'],split['u']
y,strata=(np.load('labels.npz')[c] for c in ('y','strata'))
assignment=pd.read_csv('assignment.csv')
smiles=pd.read_csv('canonical.csv',keep_default_na=False).to_numpy()
shared=pd.read_pickle('context.pkl')
assert np.array_equal(assignment.index[assignment.set=='train'],a)
assert np.array_equal(assignment.index[assignment.set=='test'],b)
assert np.array_equal(np.sort(np.r_[a,b,u]),np.arange(7302))
assert len(b)==int(np.ceil((len(a)+len(b))*.20))
assert set(smiles[a].ravel()).isdisjoint(smiles[b].ravel())
assert set(assignment.iloc[a].doi_group).isdisjoint(assignment.iloc[b].doi_group)
assert set(assignment[['donor_key','acceptor_key']].iloc[a].to_numpy().ravel()).isdisjoint(assignment[['donor_key','acceptor_key']].iloc[b].to_numpy().ravel())
assert prep.SEED==42 and cp.BATCH_SIZE==128 and cp.DEPTH==3
inner,val=map(np.sort,train_test_split(a,test_size=.15,stratify=strata[a],random_state=prep.SEED+1))
assert set(np.r_[inner,val])==set(a) and not set(val)&set(b)
ix,vx=prep.fit_context(shared,inner,val)
fit_x,test_x=prep.fit_context(shared,a,b)
np.savez_compressed('context_arrays.npz',train=fit_x,test=test_x,inner=inner,val=val)
audit=json.loads((ROOT/'input_audit.json').read_text())
assert audit['extra_trees_for_both']==prep.extra_trees_params()
cfg=dict(dims=dims,device=torch.cuda.get_device_name(device),host=socket.gethostname(),chemprop=cp.chemprop_version,torch=torch.__version__,seed=prep.SEED,checkpoints=cp.CHECKPOINTS,inner_n=len(inner),validation_n=len(val),process_dimensions=fit_x.shape[1],pretrained=False,split=hashlib.sha256(Path('assignment.csv').read_bytes()).hexdigest(),extra_trees=prep.extra_trees_params(),features=audit['process_columns']+audit['polymer_columns'],sources=audit['sources'])
emit(HERE/'protocol.json',cfg)
print('Ready',torch.cuda.get_device_name(device),prep.extra_trees_params(),fit_x.shape,test_x.shape,flush=True)
"""
src=src[:idx]+start+src[end:]
src=src.replace("keep.sum())+93","keep.sum())+fit_x.shape[1]")
assert '7302,2*h' not in src and '93==' not in src
Path('compare.py').write_text(src)
s=(pr/'fixed.py').read_text().replace('values.shape==(7302,2*h)','values.shape==(len(a)+len(b),2*h)')
assert '7302' not in s
Path('fit.py').write_text(s)
print('dimensions', [l for l in src.splitlines() if 'features\']' in l or 'len(b)' in l])
