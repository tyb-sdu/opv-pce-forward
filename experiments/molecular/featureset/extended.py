"""Compare Chemprop encoders trained with all pre-fabrication context fields."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import features as f
from run_chemprop import train_encoder, structure_vectors

def main():
    device = torch.device("cuda")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    print("GPU",torch.cuda.get_device_name(device))
    structures = pd.read_csv(f.ROOT/"canonical_smiles.csv", keep_default_na=False).to_numpy()
    for k in range(4):
        if k<3:
            with np.load(f.OUT / f"inner_{k}.npz") as p:
                i, j, order = p["fit"],p["valid"],p["order"]
            assert np.array_equal(np.sort(np.r_[i,j]),f.A)
        else:
            i, j = f.A,f.B
            order = np.r_[i,j]
        path = f.OUT / f"extended_{k}.npz"
        if path.exists():
            continue
        primary, _ = f.fit_context(f.SHARED,i,j)
        extended = [f.extra_transform(f.GROUPS[c], i,j)[0] for c in f.STANDARD]
        context = np.column_stack([primary, *extended])
        target = f.TRAIN["y"][i]
        encoder = train_encoder(structures[i], context, target, 40, device, f"extended{k}")
        vectors = structure_vectors(encoder, structures[order], device)
        assert vectors.shape == (len(order),256)
        with path.with_suffix(".part").open("wb") as w:
            np.savez_compressed(w, vectors=vectors, order=order, fit=i, valid=j)
        path.with_suffix(".part").replace(path)
        if k==3:
            torch.save({"state_dict":encoder.cpu().state_dict(), "context_size":context.shape[1],
                        "target_mean":float(target.mean()),"target_std":float(target.std())},
                       f.OUT/"chemprop_with_process.pt")
        print("SAVED",k,len(i),len(j),context.shape,flush=True)

if __name__=="__main__":
    main()
