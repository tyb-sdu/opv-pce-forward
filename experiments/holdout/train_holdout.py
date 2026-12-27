import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import train as base

ROOT = Path(base.__file__).resolve().parent
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "pooled" / "combined_data.csv"
IDENTIFIERS = ["sample_id", "source_workbook", "source_excel_row", "doi_group"]
INPUTS = ["Donor_smiles", "Acceptor_smiles", *base.POLYMER, *base.PROCESS_NUMERIC,
          *base.CATEGORICAL, "Spin_coating_rate_rpm"]
MODELS = ("Ridge", "GBRT")
SPLIT_SEED = 42

def features(rows):
    process, molecule, _, _ = base.featurize(rows[INPUTS])
    return pd.concat([process, molecule], axis=1)

def main():
    merged = pd.read_csv(SOURCE, encoding="utf-8-sig", keep_default_na=False,
                         usecols=IDENTIFIERS + [base.LABEL] + INPUTS)
    labels = pd.to_numeric(merged[base.LABEL], errors="coerce")
    valid = np.isfinite(labels)
    data = merged.loc[valid, :].assign(**{base.LABEL: labels.loc[valid]}).reset_index(drop=True)
    assert len(merged) == 7310 and len(data) == 7302
    assert data.doi_group.nunique() == 676 and data.sample_id.is_unique
    assert len(INPUTS) == 13 and base.LABEL not in INPUTS

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SPLIT_SEED)
    train_idx, test_idx = next(splitter.split(data, groups=data["doi_group"]))
    train = data.iloc[train_idx].reset_index(drop=True)
    test = data.iloc[test_idx].reset_index(drop=True)
    assert set(train.sample_id).isdisjoint(test.sample_id)
    assert set(train.doi_group).isdisjoint(test.doi_group)
    assert len(train) + len(test) == 7302
    assert train.source_workbook.nunique() == test.source_workbook.nunique() == 2

    assignments = data[IDENTIFIERS].copy()
    assignments["set"] = "train"
    assignments.loc[test_idx, "set"] = "test"
    assignments.to_csv(OUT / "split_assignments.csv", index=False, encoding="utf-8-sig")
    info = {
        "split_method": "single seeded group shuffle, held out by DOI",
        "split_seed": SPLIT_SEED,
        "target_test_group_fraction": 0.20,
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.file_digest(SOURCE.open("rb"), "sha256").hexdigest(),
        "source_counts": {split: block.source_workbook.value_counts().to_dict()
                          for split, block in (("train", train), ("test", test))},
        "train_count": len(train),
        "test_count": len(test),
        "train_doi_count": int(train.doi_group.nunique()),
        "test_doi_count": int(test.doi_group.nunique()),
        "input_columns": INPUTS,
        "target": base.LABEL,
        "models": {name: base.model_for(name).get_params() for name in MODELS},
    }
    print(json.dumps({k:info[k] for k in
          ("train_count", "test_count", "train_doi_count", "test_doi_count")}), flush=True)

    train_x, test_x = features(train), features(test)
    assert train_x.columns.equals(test_x.columns)
    train_y, test_y = train[base.LABEL].to_numpy(), test[base.LABEL].to_numpy()
    scores = {}
    test_predictions = test[IDENTIFIERS + [base.LABEL]].copy()
    for name in MODELS:
        started = time.monotonic()
        print(f"Training {name}", flush=True)
        predicted = base.predict(name, train_x, train_y, test_x)
        assert predicted.shape == test_y.shape and np.isfinite(predicted).all()
        test_predictions[name] = predicted
        scores[name] = base.metrics(test_y, predicted)
        geometry = {
            "min_prediction": float(predicted.min()),
            "max_prediction": float(predicted.max()),
            "below_minus_two": int((predicted < -2).sum()),
        }
        print(name, json.dumps(scores[name] | geometry), f"seconds={time.monotonic()-started:.1f}", flush=True)

    test_predictions.to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (OUT / "metadata.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "test_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"Experimental range {test_y.min():.2f} to {test_y.max():.2f}", flush=True)

if __name__ == "__main__":
    main()
