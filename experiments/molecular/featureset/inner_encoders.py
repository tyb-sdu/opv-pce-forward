"""Prepare independent validation partitions for learning molecular representations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from run_chemprop import structure_vectors, train_encoder, fit_context

def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    print("Device", torch.cuda.get_device_name(device), flush=True)
    with np.load(ROOT / "inputs_and_split.npz") as data:
        a = data["a"]
        b = data["b"]
        bins = data["strata"][a]
        target = data["y"][a]
    assert not np.intersect1d(a, b).size
    molecules = pd.read_csv(ROOT / "canonical_smiles.csv", keep_default_na=False).to_numpy()[a]
    process = pd.read_pickle(ROOT / "process_and_flags.pkl").iloc[a].reset_index(drop=True)
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=193)
    for k, (i, j) in enumerate(splitter.split(a, bins)):
        save = OUT / f"inner_{k}.npz"
        if save.exists():
            with np.load(save) as saved:
                assert np.array_equal(saved["fit"], a[i])
                assert np.array_equal(saved["valid"], a[j])
            continue
        x, _ = fit_context(process, i, j)
        model = train_encoder(molecules[i], x, target[i], 40, device, f"inner{k}")
        z = structure_vectors(model, molecules, device)
        assert z.shape == (len(a), 256) and np.isfinite(z).all()
        with save.with_suffix(".part").open("wb") as file:
            np.savez_compressed(file, fit=a[i], valid=a[j], order=a, embeddings=z)
        save.with_suffix(".part").replace(save)
        print("SAVED", k, len(i), len(j), flush=True)

if __name__ == "__main__":
    main()
