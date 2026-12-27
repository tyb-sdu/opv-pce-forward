"""Align the current two OPV workbooks to the existing seed-42 row split."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import pandas as pd
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from prepare import SOURCES, KEYS, PROCESS, SMILES, base
from improve import DEVICE_CATEGORY, DEVICE_NUMERIC, device_context

def main():
    split = pd.read_csv(ROOT / "split_assignments.csv")
    fields = [base.LABEL, *PROCESS, *SMILES, *base.POLYMER,
              *DEVICE_NUMERIC, *DEVICE_CATEGORY, "RMS_rough_blends_nm"]
    frames = []
    for filename, workbook, checksum in SOURCES:
        path = ROOT / "data" / filename
        assert sha256(path.read_bytes()).hexdigest() == checksum
        frame = pd.read_excel(path, usecols=fields, keep_default_na=False)
        frame["source_excel_row"] = np.arange(len(frame)) + 2
        frame["source_workbook"] = workbook
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True).iloc[split.sample_id.to_numpy()-1].reset_index(drop=True)
    assert rows.source_excel_row.equals(split.source_excel_row)
    assert rows.source_workbook.equals(split.source_workbook)
    with np.load(ROOT / "inputs_and_split.npz") as saved:
        a, b = saved["a"], saved["b"]
        assert np.array_equal(a, np.flatnonzero(split["set"].eq("train")))
        assert np.array_equal(b, np.flatnonzero(split["set"].eq("test")))
        assert (len(a),len(b)) == (5841,1461) and split.sample_id.is_unique
        np.testing.assert_allclose(rows[base.LABEL].astype(float), saved["y"], rtol=0, atol=1e-12)
    process, molecule, ids, _ = base.featurize(rows)
    shared = pd.concat((process, molecule[base.POLYMER]), axis=1)
    pd.testing.assert_frame_equal(shared, pd.read_pickle(ROOT / "process_and_flags.pkl"))
    assert np.array_equal(ids.to_numpy(), pd.read_csv(ROOT / "canonical_smiles.csv",keep_default_na=False).to_numpy())
    bits = molecule.filter(regex=r"^(Donor|Acceptor)_fp_\d+$").to_numpy(dtype=np.uint8)
    assert bits.shape == (7302,2048)
    np.save(OUT / "morgan.npy", bits)
    extra = device_context(rows)
    roughness = pd.to_numeric(rows.RMS_rough_blends_nm, errors="coerce")
    extra["RMS_rough_blends_nm"] = roughness
    valid = extra.notna()
    for name in DEVICE_CATEGORY:
        valid[name] = extra[name].ne(base.MISSING)
    coverage = pd.DataFrame({"all":valid.sum(), "train":valid.iloc[a].sum(), "test":valid.iloc[b].sum()})
    print(coverage.to_string(), flush=True)
    coverage.to_csv(OUT / "coverage.csv")
    extra.to_pickle(OUT / "extra.pkl")
    with np.load(ROOT / "chemprop_embeddings.npz") as z:
        for role, idx in [("train",a),("test",b)]:
            assert np.array_equal(z[role+"_sample_id"], split.sample_id.to_numpy()[idx])
    print("Aligned features",len(rows),len(a),len(b),flush=True)

if __name__ == "__main__":
    main()
