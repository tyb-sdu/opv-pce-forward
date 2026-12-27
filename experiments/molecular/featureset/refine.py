"""Refit the strongest 80-tree candidates at 240 trees on the same internal partitions."""
import json
from pathlib import Path
import time
import pandas as pd
import numpy as np
import features as f
from confirm import ROLES

def add_extended(blocks, k, i, j):
    with np.load(f.OUT / f"extended_{k}.npz") as saved:
        assert np.array_equal(i, saved["fit"]) and np.array_equal(j, saved["valid"])
        z, idx = saved["vectors"], pd.Index(saved["order"])
        assert idx.is_unique and set(idx) == set(np.r_[i,j])
        first,second = z[idx.get_indexer(i)], z[idx.get_indexer(j)]
    active = np.ptp(first,axis=0) != 0
    blocks["new"] = first[:,active],second[:,active]

f.ROLES.update({"Chemprop22":["new"],"Joint22":["md","ma","new"],
                "BothChem":["cd","ca","new"]})

def run():
    t = pd.read_csv(f.OUT/"screen.csv",keep_default_na=False)
    assert len(t)==192
    # Evaluate additional device features with the same formula and downstream model.
    effects = []
    for mol in ROLES:
        scores=t[t.molecule==mol].set_index("added")
        for g in f.STANDARD:
            contrasts = []
            for key in scores.index:
                if g not in key:
                    new = "".join(c for c in f.STANDARD if c==g or c in key)
                    contrasts.append(scores.loc[new,["r","mae"]].to_numpy(float) -
                                     scores.loc[key,["r","mae"]].to_numpy(float))
            assert len(contrasts)==32
            contrast_array = np.array(contrasts)
            delta_r,delta_mae = contrast_array.mean(axis=0)
            effects.append(dict(molecule=mol,group=g,delta_r=delta_r,delta_mae=delta_mae,
                                positives=int((contrast_array[:,0]>0).sum())))
    pd.DataFrame(effects).to_csv(f.OUT/"matched_effects.csv",index=False)
    f.inner_partitions(refine=True)
    for k,(blocks,_,_) in enumerate(f.PARTS):
        with np.load(f.OUT/f"inner_{k}.npz") as slot:
            add_extended(blocks,k,slot["fit"],slot["valid"])
    configs = set()
    for mol in ROLES:
        ranked = t[t.molecule==mol].sort_values(["r","mae"],ascending=[False,True])
        for x in ranked.head(5).added:
            if x not in ["", f.STANDARD, f.STANDARD[:-1], "MLAV"]:
                configs.add((mol,x,"none"))
        winner = ranked.added.iloc[0]
        if winner != f.STANDARD:
            configs.add((mol,winner,"flags"))
            configs.add((mol,winner+"X","none"))
    for mol in ["Chemprop22","Joint22","BothChem"]:
        configs.add((mol,f.STANDARD,"none"))
        similar = "Joint" if mol=="Joint22" else "Chemprop"
        winner = t[t.molecule==similar].iloc[0].added
        configs.add((mol,winner,"none"))
    print("refitting",len(configs),flush=True)
    f.batch(configs,240,"candidates.csv",workers=14)

if __name__=="__main__":
    run()
