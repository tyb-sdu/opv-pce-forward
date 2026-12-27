"""Evaluate experimental analogues as supervised, DOI-excluded training features."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

import improve
import refine_pooled as refine
import train as base
import train_pooled as pooled


PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "ensemble"
LABEL = base.LABEL
NEIGHBOR_COUNT = 48


def summarize_neighbors(similarity, y, group_weight, forbidden, prefix):
    similarity[forbidden] = -np.inf
    k = min(NEIGHBOR_COUNT, similarity.shape[1])
    indices = np.argpartition(similarity, -k, axis=1)[:, -k:]
    affinities = np.take_along_axis(similarity, indices, axis=1)
    if not np.isfinite(affinities).any(axis=1).all():
        raise ValueError("A query has no experimental precedent from an eligible DOI")
    best = affinities.max(axis=1)
    observations = y[indices]
    found = {f"{prefix}_max_similarity": best}
    for temperature, scale in [(0.035, "local"), (0.11, "broad")]:
        w = np.exp((affinities - best[:, None]) / temperature) * group_weight[indices]
        w /= w.sum(axis=1, keepdims=True)
        mean = (w * observations).sum(axis=1)
        var = (w * ((observations - mean[:, None]) ** 2)).sum(axis=1)
        found.update({
            f"{prefix}_{scale}_pce": mean,
            f"{prefix}_{scale}_std": np.sqrt(var),
            f"{prefix}_{scale}_low_pce_fraction": (w * (observations < 5)).sum(axis=1),
        })
    return found


def build_neighbor_frames(donor, acceptor, process, doi_codes, target, tr):
    doi_counts = np.bincount(doi_codes[tr])
    group_weight = 1 / np.sqrt(doi_counts[doi_codes[tr]])
    training_targets = target[tr]
    columns = {}
    cats = [c for c in process.columns if c in refine.ADDED_CATS]
    conversion = refine.transform(process.columns, cats)
    train_proc = np.clip(conversion.fit_transform(process.iloc[tr]).astype(np.float32), -6, 6)
    all_proc = np.clip(conversion.transform(process).astype(np.float32), -6, 6)
    # Block the query's DOI before looking up any PCE values. All reference
    # rows come from the outer training fold for both training and validation.
    for start in range(0, len(process), 1024):
        ix = np.arange(start, min(len(process), start + 1024))
        forb = doi_codes[ix, None] == doi_codes[tr]
        d = donor[np.ix_(ix,tr)]
        a = acceptor[np.ix_(ix,tr)]
        joint = 0.26*d + 0.34*a + 0.40*d*a
        device = rbf_kernel(all_proc[ix], train_proc, gamma=0.06)
        matched = 0.85*joint + 0.15*device
        summary = {}
        for matrix,name in [(d,"donor"),(a,"acceptor"),(joint,"pair"),(matched,"pair_process")]:
            summary.update(summarize_neighbors(matrix, training_targets, group_weight, forb, name))
        for name, values in summary.items():
            if name not in columns:
                columns[name] = np.empty(len(process), dtype=np.float32)
            columns[name][ix] = values
    return pd.DataFrame(columns)


def main():
    start = time.monotonic()
    data, before, inputs = refine.read_inputs()
    x, proc, arrays, ids = refine.enriched_features(data)
    target = data[LABEL].to_numpy(dtype=np.float64)
    doi_codes = pd.factorize(data.doi_group, sort=True)[0]
    folds, assigned, _, _ = pooled.prepare_splits(data, ids)
    if not np.array_equal(assigned, before.fold.to_numpy()):
        raise ValueError("Outer folds differ from the preceding benchmark")
    similarity = {}
    for role in refine.ROLE:
        bit, count, feature = arrays[role]
        matrix = refine.tanimoto(bit)
        matrix *= 0.6
        matrix += 0.4 * refine.tanimoto(count)
        similarity[role] = matrix

    # Use the original radius-2 fingerprints, 2D features, and engineered
    # device features alongside the analogue-based target summaries.
    base_x = x.loc[:, ~x.columns.str.contains(r"_(?:r3)_", regex=True)]
    categories = [c for c in refine.ADDED_CATS if c in base_x.columns]
    regression = np.full(len(data), np.nan)
    neighbor_only = np.full(len(data), np.nan)
    for fold, (tr, va) in enumerate(folds, start=1):
        neighbors = build_neighbor_frames(similarity["Donor"], similarity["Acceptor"], proc, doi_codes, target, tr)
        features = pd.concat([base_x, neighbors], axis=1)
        model = base.model_for("CatBoost")
        model.fit(features.iloc[tr], target[tr], cat_features=categories)
        regression[va] = model.predict(features.iloc[va])
        neighbor_only[va] = neighbors.iloc[va]["pair_process_local_pce"].to_numpy()
        print(f"ANALOGUE_FOLD {fold}/5 in {time.monotonic()-start:.1f}s", flush=True)
    if not np.isfinite(regression).all() or not np.isfinite(neighbor_only).all():
        raise ValueError("Invalid OOF analogue prediction")
    reference = before.Ensemble.to_numpy(dtype=np.float64)
    predicted = {
        "Previous_Ensemble": reference,
        "Nearest_Experimental_Analogues": neighbor_only,
        "CatBoost_with_Analogues": regression,
        "Ensemble_with_Analogues": 0.60 * reference + 0.40 * regression,
    }
    pred = before[["sample_id",pooled.SOURCE,"source_excel_row","doi_group",LABEL,"fold","material_exposure"]].assign(**predicted)
    scores, subgroups, fold_scores = [], [], []
    for name, values in predicted.items():
        lo, hi = base.bootstrap_pearson_by_doi(target, values, data.doi_group)
        scores.append({"model": name, **base.metrics(target,values), "pearson_lo95": lo, "pearson_hi95": hi})
        for fold,(_,va) in enumerate(folds,start=1):
            fold_scores.append({"model": name, "fold": fold, **base.metrics(target[va],values[va])})
        for group, mask in [
            ("PCE_LT5", target<5), ("PCE_GE15", target>=15),
            ("new_donor_or_acceptor", before.material_exposure.eq("new_donor_or_acceptor").to_numpy()),
        ]:
            subgroups.append({"model": name, "group": group, **base.metrics(target[mask],values[mask])})
    paired = improve.bootstrap_differences(target, data.doi_group, predicted, "Previous_Ensemble")
    score_table = pd.DataFrame(scores).sort_values("pearson_r",ascending=False)
    for table, name in [
        (score_table,"analogue_scores.csv"), (pd.DataFrame(paired),"analogue_paired_delta_r.csv"),
        (pd.DataFrame(subgroups),"analogue_scores_by_group.csv"),
        (pd.DataFrame(fold_scores),"analogue_scores_each_fold.csv"),
        (pred,"analogue_predictions_oof.csv"),
    ]:
        table.to_csv(OUT / name,index=False,encoding="utf-8-sig")
    info = {
        "source_workbooks": inputs, "weights": {"Previous_Ensemble": 0.60, "CatBoost_with_Analogues": 0.40},
        "reference": "Each analogue comes from the outer training set; remove the query DOI before looking up a target",
        "n": len(data), "neighbors": NEIGHBOR_COUNT,
    }
    (OUT / "analogue_metadata.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(score_table[["model","pearson_r","mae_pce_pp","rmse_pce_pp"]].to_string(index=False),flush=True)
    print("DONE",flush=True)


if __name__ == "__main__":
    main()
