"""Predict maximum OPV PCE from active-layer processing and D/A SMILES."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import re
import time

from catboost import CatBoostRegressor, __version__ as catboost_version
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor, __version__ as xgboost_version

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LABEL = "PCE_max_percent"
SEED = 42
FP_SIZE = 1024
THREADS = 6
N_BOOTSTRAP = 1200
CATEGORICAL = ["Solvent", "Additive"]
PROCESS_NUMERIC = [
    "DA_ratio_num",
    "Additive_ratio_vol_percent",
    "Blend_concentration_mg_ml",
    "Active_layer_thickness_nm",
    "Annealing_temperature_c",
    "Annealing_time_min",
]
POLYMER = ["Is_polymer_donor", "Is_polymer_acceptor"]
MISSING = "__unreported__"
NO_ADDITIVE = "__no_additive__"
NA = {"", "-", "--", "\u2014", "/", "na", "n/a", "nan", "null", "n.r.", "not reported", "unknown"}
ALIASES = {
    "Solvent": {
        "chloroform": "cf", "chcl3": "cf", "chlorobenzene": "cb", "toluene": "tol",
        "o-xy": "o-xylene", "oxylene": "o-xylene", "orthoxylene": "o-xylene",
        "1,2-dimethylbenzene": "o-xylene", "m-xy": "m-xylene", "tetrahydrofuran": "thf",
        "dichloromethane": "dcm",
    },
    "Additive": {
        "1,8-diiodooctane": "dio", "1-chloronaphthalene": "cn", "1-cn": "cn",
        "diphenyl ether": "dpe", "2-methylnaphthalene": "2-mn",
    },
}
EXPLICIT_NONE = {"none", "no", "no additive", "without additive", "additive-free", "0", "0.0"}

RDLogger.DisableLog("rdApp.error")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE, includeChirality=True)


def read_workbook(name, count):
    frame = pd.read_excel(DATA / name, engine="openpyxl", keep_default_na=False)
    frame["source_row"] = np.arange(len(frame)) + 2
    frame[LABEL] = pd.to_numeric(frame[LABEL], errors="coerce")
    frame = frame.loc[np.isfinite(frame[LABEL])].reset_index(drop=True)
    if len(frame) != count or not frame[LABEL].between(0, 100).all():
        raise ValueError(f"Unexpected number or range of PCE labels in {name}: {len(frame)}")
    frame["doi_group"] = (
        frame["DOI"].astype(str).str.strip().str.lower()
        .str.replace(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", regex=True)
        .str.rstrip(".,;")
    )
    if not frame.doi_group.str.fullmatch(r"10\.\d{4,9}/\S+").all():
        raise ValueError(f"Invalid DOI found in {name}")
    return frame


def parse_category(value, column):
    if pd.isna(value):
        return MISSING
    text = " ".join(str(value).casefold().split())
    if text in NA:
        return MISSING
    if column == "Additive" and text in EXPLICIT_NONE:
        return NO_ADDITIVE
    return ALIASES[column].get(text, text)


def parse_speed(value):
    if pd.isna(value):
        return (np.nan, np.nan, np.nan)
    text = re.sub(r"\s*rpm$", "", str(value).strip().lower())
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    if re.fullmatch(r"\d+(?:\.\d+)?(?:\s*\+\s*\d+(?:\.\d+)?)*", text) is None:
        return (np.nan, np.nan, np.nan)
    stages = [float(part) for part in text.split("+")]
    return stages[0], stages[-1], len(stages)


@lru_cache(maxsize=None)
def describe(smiles):
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None, np.zeros(FP_SIZE, dtype=np.uint8)
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return canonical, MORGAN.GetFingerprintAsNumPy(molecule)


def featurize(frame):
    process = frame[PROCESS_NUMERIC].apply(pd.to_numeric, errors="coerce")
    for column in CATEGORICAL:
        process[column] = frame[column].map(lambda value: parse_category(value, column)).astype(object)
    at_zero = (process.Additive == MISSING) & (process.Additive_ratio_vol_percent == 0)
    process.loc[at_zero, "Additive"] = NO_ADDITIVE
    spin = pd.DataFrame(
        frame.Spin_coating_rate_rpm.map(parse_speed).tolist(),
        columns=["Spin_first_rpm", "Spin_last_rpm", "Spin_stage_count"],
    )
    process = pd.concat([process, spin], axis=1)
    known_process = (
        process[PROCESS_NUMERIC + ["Spin_first_rpm"]].notna().sum(axis=1)
        + process[CATEGORICAL].ne(MISSING).sum(axis=1)
    )
    molecular = frame[POLYMER].apply(pd.to_numeric, errors="coerce")
    identities = pd.DataFrame(index=frame.index)
    fingerprints = []
    for role in ("Donor", "Acceptor"):
        raw = frame[f"{role}_smiles"].fillna("").astype(str).str.strip()
        material = [describe(x if x.casefold() not in NA else "") for x in raw]
        ids, vectors = zip(*material)
        identities[role] = pd.Series(ids, index=frame.index, dtype=object)
        molecular[f"{role}_fp_missing"] = identities[role].isna().astype(np.uint8)
        cols = [f"{role}_fp_{i}" for i in range(FP_SIZE)]
        fingerprints.append(pd.DataFrame(np.stack(vectors), columns=cols))
    molecular = pd.concat([molecular, *fingerprints], axis=1)
    return process, molecular, identities, known_process


def material_exposure(old_ids, new_ids):
    pairs = set(old_ids.dropna().itertuples(index=False, name=None))
    donors = set(old_ids.Donor.dropna())
    acceptors = set(old_ids.Acceptor.dropna())
    result = []
    for donor, acceptor in new_ids.itertuples(index=False, name=None):
        if pd.isna(donor) or pd.isna(acceptor):
            result.append("unresolved_smiles")
        elif (donor, acceptor) in pairs:
            result.append("seen_pair")
        elif donor in donors and acceptor in acceptors:
            result.append("new_pair_both_components_seen")
        else:
            result.append("new_donor_or_acceptor")
    return np.array(result)


def model_for(name):
    if name == "Ridge":
        return Ridge(alpha=10.0)
    if name == "GBRT":
        return GradientBoostingRegressor(
            n_estimators=240, learning_rate=0.06, max_depth=3, min_samples_leaf=4,
            max_features=0.4, random_state=SEED,
        )
    if name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=320, min_samples_leaf=2, max_features=0.5, n_jobs=THREADS,
            random_state=SEED,
        )
    if name == "CatBoost":
        return CatBoostRegressor(
            iterations=650, depth=6, learning_rate=0.06, loss_function="RMSE",
            random_seed=SEED, thread_count=THREADS, verbose=False, allow_writing_files=False,
        )
    if name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror", tree_method="hist", n_estimators=520,
            max_depth=5, min_child_weight=4, learning_rate=0.045, max_bin=64,
            subsample=0.9, colsample_bytree=0.45, reg_lambda=4.0,
            n_jobs=THREADS, random_state=SEED, verbosity=0,
        )
    raise ValueError(f"Unexpected model: {name}")


def predict(name, train, train_y, test):
    categories = [name for name in CATEGORICAL if name in train.columns]
    bit_pattern = re.compile(r"(Donor|Acceptor)_fp_\d+$")
    bits = [column for column in train.columns if bit_pattern.fullmatch(column)]
    continuous = [column for column in train.columns if column not in categories and not bit_pattern.fullmatch(column)]
    if bits:
        bit_train = train[bits].to_numpy()
        bits = [column for column, varies in zip(bits, bit_train.min(axis=0) != bit_train.max(axis=0)) if varies]
    features = continuous + categories + bits
    model = model_for(name)
    if isinstance(model, CatBoostRegressor):
        model.fit(train[features], train_y, cat_features=categories)
        return model.predict(test[features])
    transform = ColumnTransformer([
        ("numerical", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
        ), continuous),
        ("categorical", OneHotEncoder(
            handle_unknown="ignore", min_frequency=3, sparse_output=False, dtype=np.float32,
        ), categories),
        ("morgan", "passthrough", bits),
    ])
    pipeline = make_pipeline(transform, model)
    pipeline.fit(train[features], train_y)
    return pipeline.predict(test[features])


def metrics(y, pred):
    if len(y) == 0:
        return dict(n=0, pearson_r=None, mae_pce_pp=None, rmse_pce_pp=None, r_squared=None, bias_pce_pp=None)
    residual = np.asarray(pred, dtype=np.float64) - y
    varies = len(y) >= 2 and np.ptp(y) > 0
    r = float(np.corrcoef(y, pred)[0, 1]) if varies and np.ptp(pred) > 0 else None
    return {
        "n": len(y),
        "pearson_r": r,
        "mae_pce_pp": float(np.mean(np.abs(residual))),
        "rmse_pce_pp": float(np.sqrt(np.mean(residual**2))),
        "r_squared": float(1 - np.sum(residual**2) / np.sum((y - y.mean())**2)) if varies else None,
        "bias_pce_pp": float(np.mean(residual)),
    }


def bootstrap_pearson_by_doi(y, pred, doi):
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0:
        return None, None
    values = np.asarray(pred, dtype=np.float64)
    moments = pd.DataFrame(np.column_stack([np.ones(len(y)), y, values, y*y, values*values, y*values]))
    groups = moments.groupby(np.asarray(doi)).sum().to_numpy()
    if len(groups) < 2:
        return None, None
    draws = np.random.default_rng(SEED).integers(len(groups), size=(N_BOOTSTRAP, len(groups)))
    n, sy, sp, sy2, sp2, syp = groups[draws].sum(axis=1).T
    denom2 = (n*sy2 - sy*sy) * (n*sp2 - sp*sp)
    okay = denom2 > 0
    samples = (n[okay]*syp[okay] - sy[okay]*sp[okay]) / np.sqrt(denom2[okay])
    if len(samples) == 0:
        return None, None
    return tuple(float(x) for x in np.quantile(samples, (0.025, 0.975)))


def evaluate(name, feature_set, old_x, old_y, new_x, folds):
    start = time.monotonic()
    print(f"TRAIN {feature_set} {name}", flush=True)
    oof = np.full(len(old_y), np.nan)
    fold_metrics = []
    for fold, (train, valid) in enumerate(folds, start=1):
        if name == "Median":
            estimate = np.full(len(valid), np.median(old_y[train]))
        else:
            estimate = predict(name, old_x.iloc[train], old_y[train], old_x.iloc[valid])
        oof[valid] = estimate
        fold_metrics.append({"features": feature_set, "model": name, "fold": fold, **metrics(old_y[valid], estimate)})
    if name == "Median":
        external = np.full(len(new_x), np.median(old_y))
    else:
        external = predict(name, old_x, old_y, new_x)
    if not np.isfinite(oof).all() or not np.isfinite(external).all():
        raise ValueError(f"Invalid predictions for {name} / {feature_set}")
    historical = metrics(old_y, oof)
    # Each fold has a constant baseline. Different training medians across folds
    # can give a spurious pooled correlation, so the baseline's r is undefined.
    if name == "Median":
        historical["pearson_r"] = None
    fold_r = [m["pearson_r"] for m in fold_metrics if m["pearson_r"] is not None]
    historical["fold_r_mean"] = float(np.mean(fold_r)) if fold_r else None
    historical["fold_r_sd"] = float(np.std(fold_r, ddof=1)) if len(fold_r) > 1 else None
    print(f"FINISHED {feature_set} {name} cv_r={historical['pearson_r']} elapsed_s={time.monotonic()-start:.1f}", flush=True)
    return oof, external, historical, fold_metrics


def main():
    RESULTS.mkdir(exist_ok=True)
    old = read_workbook("historical.xlsx", 6265)
    new = read_workbook("recent.xlsx", 1037)
    if set(old.doi_group) & set(new.doi_group):
        raise ValueError("The historical and recent tables share at least one DOI")
    old_p, old_m, old_ids, old_known = featurize(old)
    new_p, new_m, new_ids, new_known = featurize(new)
    exposure = material_exposure(old_ids, new_ids)
    old_y = old[LABEL].to_numpy(dtype=np.float64)
    new_y = new[LABEL].to_numpy(dtype=np.float64)
    splits = list(GroupKFold(n_splits=5).split(old, groups=old.doi_group))
    fold_ids = np.zeros(len(old), dtype=np.int8)
    fold_summary = []
    for fold, (tr, va) in enumerate(splits, start=1):
        if set(old.doi_group.iloc[tr]) & set(old.doi_group.iloc[va]):
            raise ValueError("DOI leakage in five-fold split")
        fold_ids[va] = fold
        fold_summary.append({"fold": fold, "n": len(va), "doi_count": old.doi_group.iloc[va].nunique()})
    if not fold_ids.all():
        raise ValueError("A historical row was never assigned a validation fold")
    metadata = {
        "target": LABEL,
        "random_seed": SEED,
        "morgan": {"radius": 2, "bits_per_component": FP_SIZE, "chirality": True},
        "historical": {"n": len(old), "doi_count": old.doi_group.nunique(), "pce_median": float(np.median(old_y))},
        "recent": {"n": len(new), "doi_count": new.doi_group.nunique(), "pce_median": float(np.median(new_y))},
        "smiles_parse_failure_rows": {
            "historical": old_ids.isna().sum().astype(int).to_dict(),
            "recent": new_ids.isna().sum().astype(int).to_dict(),
        },
        "all_nine_process_fields_present": {"historical": int((old_known == 9).sum()), "recent": int((new_known == 9).sum())},
        "recent_material_exposure": {k: int(v) for k, v in zip(*np.unique(exposure, return_counts=True))},
        "folds": fold_summary,
        "software": {
            "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn_version,
            "rdkit": rdBase.rdkitVersion, "catboost": catboost_version, "xgboost": xgboost_version,
        },
        "bootstrap": {"unit": "DOI", "repetitions": N_BOOTSTRAP, "confidence": 0.95},
    }
    print("DATA", json.dumps(metadata), flush=True)
    (RESULTS / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    historical_predictions = old[["source_row", "doi_group", LABEL]].assign(fold=fold_ids, reported_process=old_known)
    recent_predictions = new[["source_row", "doi_group", LABEL]].assign(
        material_exposure=exposure, reported_process=new_known,
    )
    scores, folds, by_exposure = [], [], []

    def add_result(name, features, result):
        oof, external, cv, per_fold = result
        column = f"{features}__{name}"
        historical_predictions[column] = oof
        recent_predictions[column] = external
        holdout = metrics(new_y, external)
        lower, upper = bootstrap_pearson_by_doi(new_y, external, new.doi_group)
        holdout["pearson_lo95"], holdout["pearson_hi95"] = lower, upper
        shared = {"features": features, "model": name}
        scores.extend([
            {**shared, "split": "historical_oof", "doi_count": old.doi_group.nunique(), **cv},
            {**shared, "split": "recent_holdout", "doi_count": new.doi_group.nunique(), **holdout},
        ])
        folds.extend(per_fold)
        for group in np.unique(exposure):
            pick = exposure == group
            by_exposure.append({
                **shared, "material_exposure": group, "doi_count": new.loc[pick, "doi_group"].nunique(),
                **metrics(new_y[pick], external[pick]),
            })
        print("SCORE", json.dumps({"model": name, "features": features, "cv_r": cv["pearson_r"], "test": holdout}), flush=True)

    combined = "process_and_molecule"
    old_x = pd.concat([old_p, old_m], axis=1)
    new_x = pd.concat([new_p, new_m], axis=1)
    names = ("Ridge", "GBRT", "ExtraTrees", "CatBoost", "XGBoost", "Median")
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(evaluate, name, combined, old_x, old_y, new_x, splits): name for name in names}
        for future in as_completed(pending):
            add_result(pending[future], combined, future.result())
    by_cv = [row for row in scores if row["split"] == "historical_oof" and row["pearson_r"] is not None]
    best = max(by_cv, key=lambda row: row["pearson_r"])["model"]
    print(f"CV_BEST {best}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {
            pool.submit(evaluate, best, subset, x0, old_y, x1, splits): subset
            for subset, x0, x1 in [("process_only", old_p, new_p), ("molecule_only", old_m, new_m)]
        }
        for future in as_completed(pending):
            add_result(best, pending[future], future.result())

    for table, name in [
        (pd.DataFrame(scores).sort_values(["features", "model", "split"]), "scores.csv"),
        (pd.DataFrame(folds).sort_values(["features", "model", "fold"]), "scores_each_fold.csv"),
        (pd.DataFrame(by_exposure).sort_values(["features", "model", "material_exposure"]), "holdout_by_material.csv"),
        (historical_predictions, "predictions_historical_oof.csv"),
        (recent_predictions, "predictions_recent_holdout.csv"),
    ]:
        table.to_csv(RESULTS / name, index=False)
    metadata["best_model_by_historical_oof_r"] = best
    (RESULTS / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
