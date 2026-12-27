"""Disentangle the three sparsely reported annealing fields using training data only."""
import numpy as np
import pandas as pd
import features as f
import time

def main():
    f.inner_partitions()
    vapour,seconds,hours = f.GROUPS["V"]
    for k,(blocks,y,truth) in enumerate(f.PARTS):
        with np.load(f.OUT/f"inner_{k}.npz") as slot:
            i, j = slot["fit"],slot["valid"]
        for tag,columns in [("S",[vapour]),("T",[seconds]),("H",[hours]),("W",[vapour,seconds])]:
            blocks[tag] = f.extra_transform(columns,i,j)
        present = np.column_stack((f.EXTRA[vapour].ne(f.base.MISSING),
                                    f.EXTRA[seconds].notna(), f.EXTRA[hours].notna())).astype(np.float32)
        blocks["P"] = (present[i],present[j])
    configs = [(r,"QMLAC"+g,"none") for r in ("Morgan","Chemprop","Joint") for g in ("S","T","H","W","P")]
    screen = pd.read_csv(f.OUT/"screen.csv",keep_default_na=False)
    base = screen[screen.added.isin(["QMLAC","QMLACV"])]
    tests = f.batch(configs,80,"annealing_decomposition.csv",workers=6)
    result = pd.concat([tests,base],ignore_index=True)
    result = result.merge(base.loc[base.added.eq("QMLAC"),["molecule","r","mae"]],on="molecule",suffixes=["","_ref"])
    result["delta_r"] = result["r"]-result.r_ref
    result["delta_mae"] = result["mae"]-result.mae_ref
    result["fields"] = result.added.str.replace("QMLAC","",regex=False).map({
        "":"no_vapor_or_vacuum","P":"presence_indicators_only","S":"vapor_solvent",
        "T":"vapor_time","H":"vacuum_time","W":"vapor_solvent_and_time","V":"all_three"})
    result.to_csv(f.OUT/"annealing_ablation.csv",index=False)
    print(result.groupby("fields")[["delta_r","delta_mae"]].mean().to_string())

if __name__=="__main__":
    main()
