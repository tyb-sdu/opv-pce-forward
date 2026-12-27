"""Train an atom/bond message-passing network from the existing device data."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
HOLD=ROOT.parent
sys.path.insert(0,str(HOLD/"roles"))
import role_effects as roles

e=roles.e
LABEL=e.LABEL
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
EPOCHS=(6,12,18,24,32)
CANDIDATES={
    "Graph_only":dict(mode="graph",hidden=32,steps=3,dropout=.15,lr=.002),
    "Graph_and_CDK":dict(mode="hybrid",hidden=32,steps=3,dropout=.16,lr=.002),
    "Graph_residual":dict(mode="residual",hidden=32,steps=2,dropout=.16,lr=.0016),
}
SMILES=sorted(set(e.IDS.to_numpy().ravel()))
SMILES_INDEX={s:i for i,s in enumerate(SMILES)}
EL=(5,6,7,8,9,14,15,16,17,34,35,53)
BONDS=(Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC)
def categorical(value, choices):
    return [float(value==option) for option in choices]+[float(value not in choices)]

def graph(smiles):
    molecule=Chem.MolFromSmiles(smiles)
    assert molecule is not None
    nodes=[]
    for atom in molecule.GetAtoms():
        nodes.append(categorical(atom.GetAtomicNum(),EL)
                     +categorical(atom.GetDegree(),(0,1,2,3,4,5))
                     +categorical(atom.GetTotalNumHs(),(0,1,2,3,4))
                     +categorical(atom.GetFormalCharge(),(-1,0,1))
                     +categorical(int(atom.GetChiralTag()),(0,1,2))
                     +[float(atom.GetIsAromatic()),float(atom.IsInRing())])
    begins=[]
    ends=[]
    bonds=[]
    for edge in molecule.GetBonds():
        a,b=edge.GetBeginAtomIdx(),edge.GetEndAtomIdx()
        begins.extend([a,b])
        ends.extend([b,a])
        order=BONDS.index(edge.GetBondType()) if edge.GetBondType() in BONDS else 4
        attr=order*4+2*int(edge.GetIsConjugated())+int(edge.IsInRing())
        bonds.extend([attr,attr])
    return (np.asarray(nodes,dtype=np.float32),np.asarray(begins,dtype=np.int64),
            np.asarray(ends,dtype=np.int64),np.asarray(bonds,dtype=np.int64))

GRAPHS=[graph(s) for s in SMILES]
ATOM_DIM=GRAPHS[0][0].shape[1]
assert len(GRAPHS)==1297 and all(len(g[0])>0 for g in GRAPHS)

def packed(rows):
    current,inverse=np.unique(rows.ravel(),return_inverse=True)
    node_blocks=[]; start=[]; end=[]; bond=[]; groups=[]
    offset=0
    sizes=[]
    for i,key in enumerate(current):
        x,a,z,b=GRAPHS[int(key)]
        node_blocks.append(x)
        start.append(a+offset)
        end.append(z+offset)
        bond.append(b)
        groups.append(np.full(len(x),i,dtype=np.int64))
        sizes.append(len(x))
        offset+=len(x)
    receive=np.concatenate(end)
    degrees=np.bincount(receive,minlength=offset).astype(np.float32)
    normalizer=np.sqrt(np.maximum(degrees,1))[:,None]
    return (torch.from_numpy(np.concatenate(node_blocks)),torch.from_numpy(np.concatenate(start)),
            torch.from_numpy(receive),torch.from_numpy(np.concatenate(bond)),torch.from_numpy(np.concatenate(groups)),
            torch.tensor(sizes,dtype=torch.float32).unsqueeze(1),torch.from_numpy(normalizer),
            torch.from_numpy(inverse.reshape(rows.shape)))

class MolecularGraph(nn.Module):
    def __init__(self, process_dim, fingerprint_dim, config):
        super().__init__()
        k=config["hidden"]
        self.start=nn.Linear(ATOM_DIM,k)
        self.bond_gates=nn.ModuleList([nn.Embedding(20,k) for _ in range(config["steps"])])
        self.updates=nn.ModuleList([nn.Sequential(nn.Linear(2*k,k),nn.SiLU(),nn.Linear(k,k))
                                    for _ in self.bond_gates])
        self.norm=nn.ModuleList([nn.LayerNorm(k) for _ in self.bond_gates])
        self.donor=nn.Sequential(nn.Linear(2*k,k),nn.LayerNorm(k),nn.SiLU())
        self.acceptor=nn.Sequential(nn.Linear(2*k,k),nn.LayerNorm(k),nn.SiLU())
        self.process=nn.Sequential(nn.Linear(process_dim,32),nn.SiLU())
        self.fp=nn.Sequential(nn.Linear(fingerprint_dim,48),nn.SiLU()) if fingerprint_dim else None
        self.readout=nn.Sequential(nn.Linear(3*k+32+(48 if self.fp else 0),80),nn.LayerNorm(80),
                                   nn.SiLU(),nn.Dropout(config["dropout"]),nn.Linear(80,32),
                                   nn.SiLU(),nn.Dropout(config["dropout"]),nn.Linear(32,1))
        if config["mode"]=="residual":
            nn.init.zeros_(self.readout[-1].weight)
            nn.init.zeros_(self.readout[-1].bias)

    def forward(self, data, process, fingerprints):
        atoms,src,dst,bonds,groups,sizes,degree,pairs=data
        h=F.silu(self.start(atoms))
        for gate,update,norm in zip(self.bond_gates,self.updates,self.norm):
            messages=h[src]*torch.sigmoid(gate(bonds))
            incoming=torch.zeros_like(h)
            incoming.index_add_(0,dst,messages)
            h=norm(h+update(torch.cat((h,incoming/degree),dim=1)))
        summed=h.new_zeros((len(sizes),h.shape[1])).index_add(0,groups,h)
        squared=h.new_zeros(summed.shape).index_add(0,groups,h.square())
        mean=summed/sizes
        spread=torch.sqrt(torch.clamp(squared/sizes-mean.square(),min=0)+1e-4)
        pooled=torch.cat((mean,spread),dim=1)
        donor=self.donor(pooled[pairs[:,0]])
        acceptor=self.acceptor(pooled[pairs[:,1]])
        result=[donor,acceptor,donor*acceptor,self.process(process)]
        if self.fp is not None:
            result.append(self.fp(fingerprints))
        return self.readout(torch.cat(result,dim=1)).flatten()

def features(train,test,mode):
    process=roles.prepare_process(train,test)
    ax,bx=[x.toarray().astype(np.float32)/3 for x in process]
    if mode=="graph":
        return ax,bx,np.empty((len(ax),0),dtype=np.float32),np.empty((len(bx),0),dtype=np.float32)
    p=[]
    q=[]
    for role in ("Donor","Acceptor"):
        a=train.views["cdk8"].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        b=test.views["cdk8"].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        projection=TruncatedSVD(n_components=32,random_state=42,n_iter=5)
        ar=projection.fit_transform(a)
        br=projection.transform(b)
        scaler=StandardScaler().fit(ar)
        p.append(np.clip(scaler.transform(ar),-6,6))
        q.append(np.clip(scaler.transform(br),-6,6))
    return ax,bx,np.column_stack(p).astype(np.float32),np.column_stack(q).astype(np.float32)

def cdk_base(train,test):
    config=roles.PREDICTORS["cdk_additive"]
    a,b=roles.prepare_process(train,test)
    block=[roles.input_block(train,test,role,config) for role in ("Donor","Acceptor")]
    x=sparse.hstack([a,*[t[0] for t in block]],format="csr")
    z=sparse.hstack([b,*[t[1] for t in block]],format="csr")
    coef,intercept=roles.fit_coefficients(x,train.y,config["penalty"],train.doi,0,None)
    return z@coef+intercept

def base_offsets(train,test):
    codes=GroupKFold(n_splits=4)
    train_base=np.empty(len(train.y))
    for ix,iy in codes.split(train.y,groups=train.doi):
        a,b=train.slice(ix),train.slice(iy)
        assert set(a.doi).isdisjoint(b.doi)
        train_base[iy]=cdk_base(a,b)
    return train_base,cdk_base(train,test)

def ids(frame):
    columns=[frame.identities[c].map(SMILES_INDEX).to_numpy(dtype=np.int64) for c in ("Donor","Acceptor")]
    return np.column_stack(columns)

def fit_graph(job):
    name,block,checkpoints,seed=job
    path=ROOT/f"output_{name}_{block}_{seed}.npz"
    if path.exists():
        return
    torch.manual_seed(seed)
    generator=np.random.default_rng(seed)
    start=time.monotonic()
    train_idx=np.flatnonzero(e.BLOCK!=block) if block>=0 else np.arange(e.N)
    test_idx=np.flatnonzero(e.BLOCK==block) if block>=0 else np.arange(e.N,e.N+len(e.TEST))
    train,test=e.SET.slice(train_idx),e.SET.slice(test_idx)
    assert set(train.doi).isdisjoint(test.doi)
    config=CANDIDATES[name]
    xa,xb,fa,fb=features(train,test,config["mode"])
    xa,xb,fa,fb=map(torch.from_numpy,(xa,xb,fa,fb))
    train_ids,test_ids=ids(train),ids(test)
    base_train,base_test=base_offsets(train,test) if config["mode"]=="residual" else (0,0)
    target=train.y-base_train
    mean,std=target.mean(),target.std()
    normalized=torch.as_tensor((target-mean)/std,dtype=torch.float32)
    net=MolecularGraph(xa.shape[1],fa.shape[1],config)
    opt=torch.optim.AdamW(net.parameters(),lr=config["lr"],weight_decay=.025)
    batch=128
    held_idx=np.arange(len(test_ids))
    held_batches=[held_idx[b:b+batch] for b in range(0,len(held_idx),batch)]
    prediction=[]
    for epoch in range(1,max(checkpoints)+1):
        net.train()
        order=generator.permutation(len(train_ids))
        for start_idx in range(0,len(order),batch):
            part=order[start_idx:start_idx+batch]
            guess=net(packed(train_ids[part]),xa[part],fa[part])
            loss=F.smooth_l1_loss(guess,normalized[part],beta=.8)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),4.)
            opt.step()
        if epoch in checkpoints:
            net.eval()
            with torch.inference_mode():
                result=np.concatenate([net(packed(test_ids[part]),xb[part],fb[part]).numpy()
                                       for part in held_batches])
            result=result.astype(float)*std+mean+base_test
            assert np.isfinite(result).all() and result.shape==(len(test_idx),)
            prediction.append(result)
            print(name,block,seed,"epoch",epoch,"seconds",round(time.monotonic()-start,1),flush=True)
    temporary=path.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez(out,predictions=np.asarray(prediction),checkpoints=np.asarray(checkpoints))
    temporary.replace(path)

def batch(jobs):
    with ProcessPoolExecutor(max_workers=6) as pool:
        pending=[pool.submit(fit_graph,j) for j in jobs]
        for done in as_completed(pending):
            done.result()

def validate():
    jobs=[(name,block,EPOCHS,42) for name in CANDIDATES for block in range(3)]
    batch(jobs)
    rows=[]
    y=e.SET.y[:e.N]
    for name in CANDIDATES:
        held=[]
        for b in range(3):
            with np.load(ROOT/f"output_{name}_{b}_42.npz") as z:
                assert tuple(z["checkpoints"])==EPOCHS
                held.append(z["predictions"])
        for i,epoch in enumerate(EPOCHS):
            r=[pearsonr(y[e.BLOCK==b],held[b][i]).statistic for b in range(3)]
            rows.append(dict(model=name,epoch=epoch,mean_r=np.mean(r),**{f"r{b}":v for b,v in enumerate(r)}))
    table=pd.DataFrame(rows).sort_values("mean_r",ascending=False)
    table.to_csv(ROOT/"validation.csv",index=False)
    choice=dict(best_epoch={name:int(table[table.model.eq(name)].epoch.iloc[0]) for name in CANDIDATES},
                main_model=table.model.iloc[0],models=CANDIDATES,
                split_digest=e.digest(HOLD/"split_assignments.csv"),source_digest=e.digest(e.old.SOURCE),
                seeds=[42,103])
    (ROOT/"selection.json").write_text(json.dumps(choice,indent=2))
    print(table.round(6).to_string(index=False),flush=True)
    print("GRAPH CONFIGURATION LOCKED",flush=True)

def report():
    choice=json.loads((ROOT/"selection.json").read_text())
    assert choice["split_digest"]==e.digest(HOLD/"split_assignments.csv")
    jobs=[(name,-1,(epoch,),seed) for name,epoch in choice["best_epoch"].items() for seed in choice["seeds"]]
    batch(jobs)
    selected={}
    for name in CANDIDATES:
        items=[]
        for seed in choice["seeds"]:
            with np.load(ROOT/f"output_{name}_-1_{seed}.npz") as out:
                assert out["checkpoints"][0]==choice["best_epoch"][name]
                items.append(out["predictions"][0])
        selected[name]=np.mean(items,axis=0)
    reference=pd.read_csv(HOLD/"roles"/"test_predictions.csv",encoding="utf-8-sig")
    assert reference.sample_id.equals(e.TEST.sample_id) and reference.doi_group.equals(e.TEST.doi_group)
    np.testing.assert_allclose(reference[LABEL],e.TEST[LABEL],atol=1e-12,rtol=0)
    selected["CDK_reference"]=reference.cdk_additive.to_numpy()
    selected["Fixed_CDK_graph_blend"]=.5*(selected[choice["main_model"]]+selected["CDK_reference"])
    selected["Graph_residual_conservative"]=.65*selected["CDK_reference"]+.35*selected["Graph_residual"]
    results=pd.DataFrame([{"model":n,**roles.score(e.TEST[LABEL].to_numpy(),p)} for n,p in selected.items()])
    results.sort_values("pearson_r",ascending=False,inplace=True)
    e.TEST[e.old.KEYS+[LABEL]].assign(**selected).to_csv(ROOT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    results.to_csv(ROOT/"test_scores.csv",index=False)
    print(results.round(6).to_string(index=False),flush=True)
    print("GRAPH COMPLETE",flush=True)

if __name__=="__main__":
    if sys.argv[1]=="validate":
        validate()
    elif sys.argv[1]=="report":
        report()
    elif sys.argv[1]=="smoke":
        fit_graph(("Graph_only",0,(1,),1234))
