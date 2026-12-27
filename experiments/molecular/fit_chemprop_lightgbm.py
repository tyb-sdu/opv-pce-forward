"""Fit LightGBM to the archived Chemprop embeddings and original split (S053)."""
import argparse
import csv
import json
from pathlib import Path

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

PROTOCOL = Path(__file__).resolve().parents[2] / "results/tables/molecular/chemprop_lightgbm/protocol.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted original 128-dimension Chemprop experiment directory")
    parser.add_argument("output", type=Path, help="New directory for the fitted regressor and test scores")
    args = parser.parse_args()
    source, output = args.source, args.output
    metadata = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    with np.load(source / "inputs_and_split.npz", allow_pickle=False) as split, np.load(
        source / "chemprop_embeddings.npz", allow_pickle=False
    ) as embeddings:
        train, test, y = split["a"], split["b"], split["y"]
        if (len(train), len(test)) != (5841, 1461) or np.intersect1d(train, test).size:
            raise ValueError("Unexpected training or test membership")
        selected = embeddings["embedding_columns_used"]
        np.testing.assert_array_equal(selected, np.ptp(embeddings["train"], axis=0) != 0)
        x_train = np.column_stack((split["process_train"], embeddings["train"][:, selected]))
        x_test = np.column_stack((split["process_test"], embeddings["test"][:, selected]))
        test_ids = embeddings["test_sample_id"]

    assignments = pd.read_csv(source / "split_assignments.csv")
    np.testing.assert_array_equal(np.flatnonzero(assignments["set"].eq("train")), train)
    np.testing.assert_array_equal(np.flatnonzero(assignments["set"].eq("test")), test)
    np.testing.assert_array_equal(assignments["sample_id"].to_numpy()[test], test_ids)
    if x_train.shape[1] != 309 or x_test.shape[1] != 309:
        raise ValueError("Unexpected feature dimensions")
    columns = [f"feature_{i:03d}" for i in range(x_train.shape[1])]
    estimator = LGBMRegressor(**metadata["parameters"])
    estimator.fit(pd.DataFrame(x_train, columns=columns), y[train])
    predictions = estimator.predict(pd.DataFrame(x_test, columns=columns))
    # Reuse the feature transformer that was fitted on the original training rows.
    context = joblib.load(source / "chemprop_extra_trees.joblib")["context_transformer"]
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump({"model": estimator, "embedding_columns_used": selected,
                 "context_transformer": context, "feature_names": columns},
                output / "LightGBM.joblib", compress=3)
    pd.DataFrame({"sample_id": test_ids, "experimental_pce": y[test], "predicted_pce": predictions}).to_csv(
        output / "test_predictions.csv", index=False
    )
    metrics = {
        "model": "LightGBM", "n": len(test),
        "pearson_r": f"{pearsonr(y[test], predictions).statistic:.2f}",
        "mae_pce_pp": f"{mean_absolute_error(y[test], predictions):.2f}",
        "rmse_pce_pp": f"{root_mean_squared_error(y[test], predictions):.2f}",
        "r2": f"{r2_score(y[test], predictions):.2f}",
    }
    with (output / "test_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, metrics, lineterminator="\n")
        writer.writeheader()
        writer.writerow(metrics)


if __name__ == "__main__":
    main()
