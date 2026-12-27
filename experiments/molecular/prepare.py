"""Prepare the two supplied OPV workbooks and rerun the matched Morgan control."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import StratifiedShuffleSplit

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parent
PREVIOUS = PROJECT / "holdout"
sys.path.insert(0, str(PROJECT))
import train as base
import strict_models

SEED = 42
BOUNDS = [*range(0, 20, 2), np.inf]
SOURCES = (
    ("normalized.xlsx", "OPV_database_b02_renormalized.xlsx",
     "97d88653ebe3a13f86ab968175de77ede7c2b960f94e77c36e843ea81210e138"),
    ("recent.xlsx", "2025.1-2026.7终.xlsx",
     "bf9f3aea1fbd9a4156f93a9f77e729cece3a62ddb86da34efa5ecf4b5dfc8f0b"),
)
SMILES = ["Donor_smiles", "Acceptor_smiles"]
PROCESS = [*base.PROCESS_NUMERIC, *base.CATEGORICAL, "Spin_coating_rate_rpm"]
KEYS = ["sample_id", "source_workbook", "source_excel_row", "doi_group"]

def write_json(path, obj):
    path = RUN / path
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)

def keyed_rows():
    frames = []
    for filename, name, expected in SOURCES:
        path = RUN / "data" / filename
        assert sha256(path.read_bytes()).hexdigest() == expected, filename
        sheet = pd.read_excel(path, keep_default_na=False, usecols=[
            "DOI", base.LABEL, *SMILES, *base.POLYMER, *PROCESS,
        ])
        sheet.insert(0, "source_excel_row", np.arange(len(sheet)) + 2)
        sheet.insert(0, "source_workbook", name)
        frames.append(sheet)
    rows = pd.concat(frames, ignore_index=True)
    assert len(rows) == 7310
    rows.insert(0, "sample_id", np.arange(1, len(rows) + 1))
    rows[base.LABEL] = pd.to_numeric(rows[base.LABEL], errors="coerce")
    rows = rows.loc[np.isfinite(rows[base.LABEL])].reset_index(drop=True)
    rows["doi_group"] = (rows.DOI.str.strip().str.lower()
        .str.replace(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", regex=True)
        .str.rstrip(".,;"))
    assert len(rows) == 7302 and rows.sample_id.is_unique
    assert rows[base.LABEL].between(0, 100).all()
    order = pd.read_csv(PREVIOUS / "stratified/splits/assignment_42.csv")[KEYS]
    rows = rows.set_index("sample_id").loc[order.sample_id].reset_index()
    assert rows[KEYS].equals(order)
    return rows

def split_rows(rows):
    strata = pd.cut(rows[base.LABEL], BOUNDS, right=False).cat.codes.to_numpy()
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    a, b = (np.sort(v) for v in next(split.split(np.zeros(len(rows)), strata)))
    assert (len(a), len(b)) == (5841, 1461)
    assert np.array_equal(np.sort(np.r_[a, b]), np.arange(len(rows)))
    assignment = rows[KEYS].copy()
    assignment["set"] = "train"
    assignment.loc[b, "set"] = "test"
    frozen = pd.read_csv(PREVIOUS / "stratified/splits/assignment_42.csv")
    assert assignment.equals(frozen[assignment.columns]), "Row and split alignment changed"
    assignment = assignment.assign(pce_bin=frozen.pce_bin)
    assignment.to_csv(RUN / "split_assignments.csv", index=False, encoding="utf-8-sig")
    return a, b, strata, assignment

def fit_context(frame, fit_idx, query_idx):
    transformer = strict_models.preprocess(frame.columns)
    train = transformer.fit_transform(frame.iloc[fit_idx])
    query = transformer.transform(frame.iloc[query_idx])
    assert np.isfinite(train).all() and np.isfinite(query).all()
    return train, query

def extra_trees_params():
    frozen = json.loads((PREVIOUS / "tuning/selected.json").read_text())
    return dict(frozen["models"]["ExtraTrees"]["parameters"], random_state=SEED, n_jobs=6)

def scores(y, prediction):
    assert prediction.shape == y.shape and np.isfinite(prediction).all()
    return {
        "n": len(y),
        "pearson_r": float(pearsonr(y, prediction).statistic),
        "mae_pce_pp": float(mean_absolute_error(y, prediction)),
    }

def main():
    rows = keyed_rows()
    a, b, strata, assignment = split_rows(rows)
    process, molecular, identities, _ = base.featurize(rows)
    assert not identities.isna().any().any()
    context = pd.concat((process, molecular[base.POLYMER]), axis=1)
    bits = molecular.filter(regex=r"^(Donor|Acceptor)_fp_\d+$")
    assert bits.shape == (len(rows), 2048)
    varying = bits.iloc[a].max(axis=0).ne(bits.iloc[a].min(axis=0))
    plain_a, plain_b = fit_context(context, a, b)
    # This is the same preprocessing as the previous ExtraTrees configuration.
    morgan_a = np.column_stack((plain_a, bits.loc[:, varying].iloc[a]))
    morgan_b = np.column_stack((plain_b, bits.loc[:, varying].iloc[b]))
    y = rows[base.LABEL].to_numpy(dtype=float)
    context.to_pickle(RUN / "process_and_flags.pkl")
    identities.to_csv(RUN / "canonical_smiles.csv", index=False)
    np.savez_compressed(RUN / "inputs_and_split.npz", a=a, b=b, y=y, strata=strata,
                        process_train=plain_a, process_test=plain_b)
    seen_pairs = set(identities.iloc[a].itertuples(index=False, name=None))
    xtra = extra_trees_params()
    audit = {
        "sources": [{"workbook": name, "sha256": digest,
                     "records": int(rows.source_workbook.eq(name).sum())}
                    for _, name, digest in SOURCES],
        "target": base.LABEL, "process_columns": PROCESS, "polymer_columns": base.POLYMER,
        "target_strata": "[0,2), ..., [16,18), [18,+inf)", "split_seed": SEED,
        "n_train": len(a), "n_test": len(b),
        "test_seen_pairs": sum(pair in seen_pairs for pair in identities.iloc[b].itertuples(index=False, name=None)),
        "morgan": {"radius": 2, "bits_per_role": 1024, "use_chirality": True,
                   "varying_bits": int(varying.sum())},
        "extra_trees_for_both": xtra,
    }
    write_json("input_audit.json", audit)
    print("DATA_READY", json.dumps(audit, ensure_ascii=False), flush=True)
    model = ExtraTreesRegressor(**xtra).fit(morgan_a, y[a])
    prediction = model.predict(morgan_b)
    result = scores(y[b], prediction)
    ref = pd.read_csv(PREVIOUS / "fingerprint_comparison/paired_predictions_42.csv")
    assert ref.sample_id.equals(assignment.sample_id.iloc[b].reset_index(drop=True))
    np.testing.assert_allclose(y[b], ref[base.LABEL], rtol=0, atol=1e-12)
    discrepancy = float(np.max(np.abs(prediction - ref.ExtraTrees_Morgan)))
    np.save(RUN / "morgan_predictions.npy", prediction)
    write_json("morgan_scores.json", result | {"max_abs_difference_from_previous_run": discrepancy})
    print("MORGAN_READY", json.dumps(result), "max_previous_difference", discrepancy, flush=True)

if __name__ == "__main__":
    main()
