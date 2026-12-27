"""Combine the two supplied OPV tables and benchmark PCE regression by DOI."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GroupKFold

import improve
import train as base


PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "pooled"
SEED = base.SEED
LABEL = base.LABEL
SOURCE = "source_workbook"
FINGERPRINTS = "工艺和分子指纹"
EXTENDED = "分子二维描述符和器件工艺"
MODEL_CONFIGS = {
    "Ridge": ("Ridge", "original"),
    "GBRT": ("GBRT", "original"),
    "ExtraTrees": ("ExtraTrees", "original"),
    "CatBoost": ("CatBoost", "original"),
    "XGBoost": ("XGBoost", "original"),
    "CatBoost_Extended": ("CatBoost", "device"),
    "CatBoost_Extended_ID": ("CatBoost", "device_id"),
    "XGBoost_Extended": ("XGBoost", "device"),
    "CatBoost_Process_Only": ("CatBoost", "process"),
    "CatBoost_Molecule_Only": ("CatBoost", "molecule"),
}
SOURCE_COLUMNS = [
    "DOI", "Year", "Donor", "Acceptor", "Donor_smiles", "Acceptor_smiles",
    *base.POLYMER,
    *base.PROCESS_NUMERIC, *base.CATEGORICAL, "Spin_coating_rate_rpm",
    *improve.DEVICE_NUMERIC, *improve.DEVICE_CATEGORY, LABEL,
]
ENSEMBLE = {
    "CatBoost_Extended_ID": 0.35,
    "XGBoost_Extended": 0.40,
    "Tanimoto_KRR": 0.25,
}


def combine_workbooks():
    sources = json.loads((PROJECT / "dataset_sources.json").read_text(encoding="utf-8"))
    if len(sources) != 2:
        raise ValueError("The manifest must contain exactly the two supplied workbooks")
    parts = []
    for entry in sources:
        raw = pd.read_excel(PROJECT / entry["data"], engine="openpyxl", keep_default_na=False)
        rows = raw.loc[:, SOURCE_COLUMNS].copy()
        rows.insert(0, "source_excel_row", np.arange(len(rows)) + 2)
        rows.insert(0, SOURCE, entry["workbook"])
        parts.append(rows)
    merged = pd.concat(parts, ignore_index=True)
    values = pd.to_numeric(merged[LABEL], errors="coerce")
    has_label = np.isfinite(values)
    merged[LABEL] = values.where(has_label)
    if len(merged) != 7310 or has_label.sum() != 7302:
        raise ValueError(f"Unexpected merged size or labeled count: {len(merged)}, {has_label.sum()}")

    merged["doi_group"] = (
        merged.DOI.astype(str).str.strip().str.lower().str.replace(
            r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", regex=True,
        ).str.rstrip(".,;")
    )
    if not merged.loc[has_label, "doi_group"].str.fullmatch(r"10\.\d{4,9}/\S+").all():
        raise ValueError("An eligible sample lacks a valid DOI for the pooled group split")
    if not merged.loc[has_label, LABEL].between(0, 100).all():
        raise ValueError("A PCE label is outside the percentage scale")
    merged.insert(0, "sample_id", np.arange(1, len(merged) + 1))
    merged.to_csv(OUT / "combined_data.csv", index=False, encoding="utf-8-sig")
    return merged.loc[has_label].reset_index(drop=True), sources, int(len(merged))


def assemble_features(data):
    process, mol, ids, known_proc = base.featurize(data)
    two_d, molecule_ids = improve.structure_features(ids)
    devices = improve.device_context(data)
    original = pd.concat([process, mol], axis=1)
    extended = pd.concat([original, two_d, devices], axis=1)
    return {
        "original": original,
        "device": extended,
        "device_id": pd.concat([extended, molecule_ids], axis=1),
        "process": process,
        "molecule": mol,
        "kernel_process": pd.concat([process, devices], axis=1),
    }, ids, known_proc


def fit_oof(name, model, variant, x, y, folds):
    print(f"TRAIN {name}", flush=True)
    start = time.monotonic()
    result = np.full(len(y), np.nan)
    predict = base.predict if variant in {"original", "process", "molecule"} else improve.predict
    for tr, va in folds:
        result[va] = predict(model, x.iloc[tr], y[tr], x.iloc[va])
    print(f"FITTED {name} {time.monotonic()-start:.1f}s", flush=True)
    return result


def fit_kernel_oof(process, mol, y, folds):
    name = "Tanimoto_KRR"
    start = time.monotonic()
    print(f"TRAIN {name}", flush=True)
    donor, acceptor = (
        improve.tanimoto(np.ascontiguousarray(mol.filter(regex=fr"^{role}_fp_\d+$").to_numpy(dtype=np.float32)))
        for role in improve.MOLECULE_DOMAIN
    )
    similarity = 0.375 * (donor + acceptor) + 0.25 * donor * acceptor
    del donor, acceptor
    categoricals = [c for c in process.columns if c in base.CATEGORICAL + improve.DEVICE_CATEGORY]
    numerical = [c for c in process.columns if c not in categoricals]
    result = np.full(len(y), np.nan)
    for tr, va in folds:
        featurizer = improve.preprocess(categoricals, numerical)
        tr_x = np.clip(featurizer.fit_transform(process.iloc[tr]).astype(np.float32), -6, 6)
        va_x = np.clip(featurizer.transform(process.iloc[va]).astype(np.float32), -6, 6)

        def kernel(matrix, rows):
            m = similarity[np.ix_(rows, tr)]
            p = rbf_kernel(matrix, tr_x, gamma=0.06)
            return 0.65 * m + 0.20 * p + 0.15 * m * p

        gram = kernel(tr_x, tr)
        gram.flat[::len(tr) + 1] += 0.60
        factor = cho_factor(gram, overwrite_a=True, check_finite=False)
        center = y[tr].mean()
        dual = cho_solve(factor, y[tr] - center, check_finite=False)
        result[va] = kernel(va_x, va) @ dual + center
    print(f"FITTED {name} {time.monotonic()-start:.1f}s", flush=True)
    return result


def prepare_splits(data, ids):
    folds = list(GroupKFold(n_splits=5).split(data, groups=data.doi_group))
    assigned = np.zeros(len(data), dtype=np.uint8)
    exposure = np.empty(len(data), dtype=object)
    sizes = []
    for i, (tr, va) in enumerate(folds, start=1):
        train, valid = data.iloc[tr], data.iloc[va]
        if set(train.doi_group) & set(valid.doi_group):
            raise ValueError("A DOI appears on both sides of an evaluation fold")
        if assigned[va].any():
            raise ValueError("A row appears in more than one validation fold")
        if train[SOURCE].nunique() != 2 or valid[SOURCE].nunique() != 2:
            raise ValueError("Both workbooks must be represented in both parts of every fold")
        assigned[va] = i
        exposure[va] = base.material_exposure(ids.iloc[tr], ids.iloc[va])
        sizes.append({
            "fold": i, "train_n": len(tr), "validation_n": len(va),
            "validation_dois": int(valid.doi_group.nunique()),
            "workbook_counts_in_validation": valid[SOURCE].value_counts().to_dict(),
        })
    if not assigned.all():
        raise ValueError("Missing validation predictions for some samples")
    return folds, assigned, exposure, sizes


def feature_label(name):
    if name in {"CatBoost_Process_Only", "CatBoost_Molecule_Only", "Tanimoto_KRR", "Ensemble"}:
        return {
            "CatBoost_Process_Only": "仅活性层工艺",
            "CatBoost_Molecule_Only": "仅分子指纹和聚合物标记",
            "Tanimoto_KRR": "分子指纹相似度和工艺",
            "Ensemble": "扩展特征的树模型与相似度核岭回归",
        }[name]
    if MODEL_CONFIGS[name][1] == "device_id":
        return EXTENDED + "，含供受体结构ID"
    return FINGERPRINTS if MODEL_CONFIGS[name][1] == "original" else EXTENDED


def save_metrics(data, y, predictions, folds, assigned, exposure):
    table = data[["sample_id", SOURCE, "source_excel_row", "doi_group", LABEL]].copy()
    table["fold"] = assigned
    table["material_exposure"] = exposure
    scores, by_fold, by_exposure = [], [], []
    for name, pce in predictions.items():
        if not np.isfinite(pce).all():
            raise ValueError(f"Missing or non-finite predictions for {name}")
        table[name] = pce
        fold_scores = []
        for i, (_, va) in enumerate(folds, start=1):
            metric = base.metrics(y[va], pce[va])
            by_fold.append({
                "model": name, "fold": i, "doi_count": int(data.iloc[va].doi_group.nunique()), **metric,
            })
            fold_scores.append(metric["pearson_r"])
        lo, hi = base.bootstrap_pearson_by_doi(y, pce, data.doi_group)
        scores.append({
            "model": name, "feature_description": feature_label(name), "doi_count": int(data.doi_group.nunique()),
            **base.metrics(y, pce), "pearson_lo95": lo, "pearson_hi95": hi,
            "fold_r_mean": float(np.mean(fold_scores)), "fold_r_sd": float(np.std(fold_scores, ddof=1)),
        })
        for cohort in sorted(set(exposure)):
            mask = exposure == cohort
            by_exposure.append({
                "model": name, "material_exposure": cohort, "doi_count": int(data.loc[mask, "doi_group"].nunique()),
                **base.metrics(y[mask], pce[mask]),
            })
    sorted_scores = pd.DataFrame(scores).sort_values("pearson_r", ascending=False)
    for frame, name in [
        (sorted_scores, "scores.csv"),
        (pd.DataFrame(by_fold).sort_values(["model", "fold"]), "scores_each_fold.csv"),
        (pd.DataFrame(by_exposure).sort_values(["model", "material_exposure"]), "scores_by_material.csv"),
        (table, "predictions_oof.csv"),
        (
            pd.DataFrame(improve.bootstrap_differences(y, data.doi_group, predictions, "CatBoost")),
            "paired_against_catboost.csv",
        ),
    ]:
        frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(sorted_scores[["model", "pearson_r", "mae_pce_pp", "rmse_pce_pp"]].to_string(index=False), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    data, sources, raw_count = combine_workbooks()
    x, ids, n_process = assemble_features(data)
    y = data[LABEL].to_numpy(dtype=np.float64)
    folds, assigned, exposure, sizes = prepare_splits(data, ids)
    metadata = {
        "sources": sources, "target": LABEL, "n_merged": raw_count, "n_labeled": len(data),
        "n_missing_target": raw_count - len(data), "dois_with_labels": int(data.doi_group.nunique()),
        "n_all_nine_active_layer_parameters": int((n_process == 9).sum()),
        "smiles_parse_failed": ids.isna().sum().astype(int).to_dict(),
        "folds": sizes, "seed": SEED, "fixed_ensemble_weights": ENSEMBLE,
        "bootstrap": {"unit": "DOI", "repetitions": base.N_BOOTSTRAP, "confidence": 0.95},
        "feature_columns_in_joined_input": SOURCE_COLUMNS,
        "excluded_from_features": ["source filenames", "row numbers", "publication year", "DOI", "PCE label"],
        "validation": "Pool both workbooks before splitting. GroupKFold by normalized DOI. Each record with a numeric maximum PCE is predicted once from a fold that excludes its DOI.",
    }
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("MERGED", raw_count, "LABELED", len(data), "DOIS", data.doi_group.nunique(), flush=True)
    for row in sizes:
        print("FOLD", row["fold"], "train", row["train_n"], "validation", row["validation_n"], "DOIs", row["validation_dois"], flush=True)
    predictions = {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = {
            workers.submit(fit_oof, name, model, variant, x[variant], y, folds): name
            for name, (model, variant) in MODEL_CONFIGS.items()
        }
        pending[workers.submit(fit_kernel_oof, x["kernel_process"], x["molecule"], y, folds)] = "Tanimoto_KRR"
        for complete in as_completed(pending):
            name = pending[complete]
            pce = complete.result()
            print("PARTIAL_RESULT", name, json.dumps(base.metrics(y, pce)), flush=True)
            predictions[name] = pce
    predictions["Ensemble"] = sum(weight * predictions[name] for name, weight in ENSEMBLE.items())
    save_metrics(data, y, predictions, folds, assigned, exposure)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
