"""Evaluate structure and process improvements against the frozen first run."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from scipy.linalg import cho_factor, cho_solve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import train as base


HERE = Path(__file__).resolve().parent
OUT = HERE / "extensions"
ORIGINAL = HERE / "results"
DEVICE_CATEGORY = ["Device_structure_type", "ETL_material", "HTL_material", "Solvent_vapor_annealing"]
DEVICE_NUMERIC = [
    "ETL_thickness_nm", "HTL_thickness_nm", "ETL_concentration _mg_ml", "HTL_concentration _mg_ml",
    "Device_area_cm2", "Donor_concentration_mg_ml", "Acceptor_concentration_mg_ml",
    "Solvent_vapor_annealing_time_s", "Vac_annealing_time_h",
]
MOL_IDS = ["Donor_structure_id", "Acceptor_structure_id"]
MOLECULE_DOMAIN = ("Donor", "Acceptor")
DESCRIPTORS = (
    "mol_weight", "logp", "tpsa", "rotatable", "aromatic_rings", "heteroaromatic_rings",
    "aliphatic_rings", "fraction_sp3", "h_bond_donors", "h_bond_acceptors",
    "heavy_atoms", "carbons", "nitrogens", "oxygens", "fluorines", "chlorines", "sulfurs",
)
BITS = re.compile(r"(Donor|Acceptor)_fp_\d+$")
CANDIDATES = [
    ("Cat_2D", "CatBoost", "2d", False),
    ("Cat_2D_device", "CatBoost", "device", False),
    ("Cat_2D_device_ID", "CatBoost", "device_id", False),
    ("XGB_2D_device", "XGBoost", "device", False),
    ("XGB_2D_device_recent_weight", "XGBoost", "device", True),
]
BLENDS = {
    "Blend_baseline": {"Base_CatBoost": 0.5, "Base_XGBoost": 0.5},
    "Blend_device": {"Cat_2D_device": 0.5, "XGB_2D_device": 0.5},
    "Blend_diverse": {"Cat_2D_device_ID": 0.35, "XGB_2D_device": 0.40, "Tanimoto_KRR": 0.25},
}


def category(value):
    if pd.isna(value):
        return base.MISSING
    text = " ".join(str(value).casefold().split())
    if text in base.NA:
        return base.MISSING
    if text in base.EXPLICIT_NONE:
        return "__explicit_none__"
    text = re.sub(r"\s*([:/])\s*", r"\1", text)
    return "pedot:pss" if text in {"pedot pss", "pedot-pss", "pedot/pss"} else text


def device_context(frame):
    values = frame[DEVICE_NUMERIC].apply(pd.to_numeric, errors="coerce").copy()
    values.rename(columns=lambda x: x.replace(" _", "_"), inplace=True)
    for name in DEVICE_CATEGORY:
        values[name] = frame[name].map(category).astype(object)
    return values


@lru_cache(maxsize=None)
def molecule_descriptors(canonical):
    if canonical is None or pd.isna(canonical):
        return (np.nan,) * len(DESCRIPTORS)
    molecule = Chem.MolFromSmiles(canonical)
    if molecule is None:
        raise ValueError("Could not parse a canonical SMILES built by RDKit")
    elements = np.bincount([atom.GetAtomicNum() for atom in molecule.GetAtoms()], minlength=18)
    return (
        Descriptors.MolWt(molecule),
        Crippen.MolLogP(molecule),
        rdMolDescriptors.CalcTPSA(molecule),
        rdMolDescriptors.CalcNumRotatableBonds(molecule),
        rdMolDescriptors.CalcNumAromaticRings(molecule),
        rdMolDescriptors.CalcNumAromaticHeterocycles(molecule),
        rdMolDescriptors.CalcNumAliphaticRings(molecule),
        rdMolDescriptors.CalcFractionCSP3(molecule),
        rdMolDescriptors.CalcNumHBD(molecule),
        rdMolDescriptors.CalcNumHBA(molecule),
        molecule.GetNumHeavyAtoms(),
        *(elements[k] for k in (6, 7, 8, 9, 17, 16)),
    )


def structure_features(ids):
    descriptor_frames = []
    structure_ids = {}
    for role in MOLECULE_DOMAIN:
        descriptors = ids[role].map(molecule_descriptors)
        descriptor_frames.append(pd.DataFrame(
            descriptors.tolist(), columns=[f"{role}_2d_{k}" for k in DESCRIPTORS],
        ))
        structure_ids[f"{role}_structure_id"] = ids[role].map(
            lambda smi: base.MISSING if pd.isna(smi) else hashlib.blake2b(smi.encode(), digest_size=12).hexdigest()
        ).astype(object)
    return pd.concat(descriptor_frames, axis=1), pd.DataFrame(structure_ids)


def make_features(frame):
    process, molecule, ids, _ = base.featurize(frame)
    continuous, molecule_ids = structure_features(ids)
    device = device_context(frame)
    original = pd.concat([process, molecule], axis=1)
    enriched = pd.concat([original, continuous], axis=1)
    device_enriched = pd.concat([enriched, device], axis=1)
    with_id = pd.concat([device_enriched, molecule_ids], axis=1)
    return {
        "original": original, "2d": enriched, "device": device_enriched, "device_id": with_id,
        "kernel_process": pd.concat([process, device], axis=1),
    }, ids, molecule


def preprocess(categories, numerical, bits=()):
    return ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
        ), numerical),
        ("category", OneHotEncoder(
            handle_unknown="ignore", min_frequency=3, sparse_output=False, dtype=np.float32,
        ), categories),
        ("morgan", "passthrough", list(bits)),
    ])


def training_weights(year):
    # The newest training year has weight one before normalization.
    weights = np.maximum(0.2, np.exp2((year - year.max()) / 3.0))
    return weights / weights.mean()


def predict(model_name, train, target, test, weights=None):
    categories = [col for col in base.CATEGORICAL + DEVICE_CATEGORY + MOL_IDS if col in train.columns]
    bit_columns = [col for col in train.columns if BITS.fullmatch(col)]
    numerical = [col for col in train.columns if col not in categories and not BITS.fullmatch(col)]
    if bit_columns:
        bits = train[bit_columns].to_numpy()
        varying = bits.min(axis=0) != bits.max(axis=0)
        bit_columns = [col for col, keep in zip(bit_columns, varying) if keep]
    features = numerical + categories + bit_columns
    model = base.model_for(model_name)
    if model_name == "CatBoost":
        if any(col in MOL_IDS for col in categories):
            model.set_params(max_ctr_complexity=1)
        model.fit(train[features], target, cat_features=categories, sample_weight=weights)
        result = model.predict(test[features])
    else:
        pipeline = make_pipeline(preprocess(categories, numerical, bit_columns), model)
        kwargs = {} if weights is None else {"xgbregressor__sample_weight": weights}
        pipeline.fit(train[features], target, **kwargs)
        result = pipeline.predict(test[features])
    return np.asarray(result, dtype=np.float64)


def evaluate_tree(name, model, feature_set, weighted, x, y, year, folds, temporal, external):
    start = time.monotonic()
    print(f"TRAIN {name}", flush=True)

    def fit_indices(tr, va):
        weights = training_weights(year[tr]) if weighted else None
        return predict(model, x.iloc[tr], y[tr], x.iloc[va], weights)

    oof = np.empty(len(y), dtype=np.float64)
    for fold, (tr, va) in enumerate(folds, start=1):
        oof[va] = fit_indices(tr, va)
    forward = fit_indices(*temporal)
    recent = fit_indices(np.arange(len(y)), external)
    print(f"FITTED {name} grouped_r={base.metrics(y, oof)['pearson_r']:.6f} secs={time.monotonic() - start:.1f}", flush=True)
    return oof, forward, recent


def tanimoto(bits):
    matrix = bits @ bits.T
    n_bits = bits.sum(axis=1, dtype=np.float32)
    union = np.maximum(n_bits[:, None] + n_bits[None, :] - matrix, 1)
    np.divide(matrix, union, out=matrix)
    return matrix


def evaluate_kernel(proc, bits, y, folds, temporal, external):
    start = time.monotonic()
    name = "Tanimoto_KRR"
    print(f"TRAIN {name}", flush=True)
    donor, acceptor = (
        tanimoto(np.ascontiguousarray(bits.filter(regex=f"^{role}_fp_\\d+$").to_numpy(dtype=np.float32)))
        for role in MOLECULE_DOMAIN
    )
    molecular = 0.375 * (donor + acceptor) + 0.25 * donor * acceptor
    del donor, acceptor
    categories = [col for col in proc.columns if col in base.CATEGORICAL + DEVICE_CATEGORY]
    numeric = [col for col in proc.columns if col not in categories]

    def fit_indices(tr, va):
        converter = preprocess(categories, numeric)
        train = np.clip(converter.fit_transform(proc.iloc[tr]).astype(np.float32), -6, 6)
        valid = np.clip(converter.transform(proc.iloc[va]).astype(np.float32), -6, 6)

        def kernel(features, ix):
            m = molecular[np.ix_(ix, tr)]
            p = rbf_kernel(features, train, gamma=0.06)
            return 0.65 * m + 0.20 * p + 0.15 * m * p

        train_gram = kernel(train, tr)
        train_gram.flat[::len(tr) + 1] += 0.60
        mean = y[tr].mean()
        factor = cho_factor(train_gram, overwrite_a=True, check_finite=False)
        dual = cho_solve(factor, y[tr] - mean, check_finite=False)
        return kernel(valid, va) @ dual + mean

    oof = np.empty(len(y), dtype=np.float64)
    for tr, va in folds:
        oof[va] = fit_indices(tr, va)
    forward = fit_indices(*temporal)
    recent = fit_indices(np.arange(len(y)), external)
    print(f"FITTED {name} grouped_r={base.metrics(y, oof)['pearson_r']:.6f} secs={time.monotonic() - start:.1f}", flush=True)
    return oof, forward, recent


def load_baselines(old, new, folds, temporal, features, y):
    old_prior = pd.read_csv(ORIGINAL / "predictions_historical_oof.csv")
    recent_prior = pd.read_csv(ORIGINAL / "predictions_recent_holdout.csv")
    expected_folds = np.zeros(len(old), dtype=np.int8)
    for n, (_, va) in enumerate(folds, start=1):
        expected_folds[va] = n
    if not np.array_equal(expected_folds, old_prior.fold.to_numpy()):
        raise ValueError("The frozen baseline validation folds did not match")
    for model_frame, pred_frame in [(old, old_prior), (new, recent_prior)]:
        if (
            not np.array_equal(model_frame.source_row.to_numpy(), pred_frame.source_row)
            or not np.array_equal(model_frame.doi_group.to_numpy(), pred_frame.doi_group)
            or not np.allclose(model_frame[base.LABEL], pred_frame[base.LABEL], rtol=0, atol=1e-10)
        ):
            raise ValueError("The frozen baseline predictions did not match workbook rows")
    tr, va = temporal
    result = {}
    for name in ("CatBoost", "XGBoost"):
        col = "process_and_molecule__" + name
        pred = recent_prior[col].to_numpy()
        if name == "XGBoost":
            pred = pred.astype(np.float32).astype(np.float64)
        result["Base_" + name] = (
            old_prior[col].to_numpy(),
            predict(name, features.iloc[tr], y[tr], features.iloc[va]),
            pred,
        )
    print("FITTED baseline models on the 2024 temporal split", flush=True)
    return result


def bootstrap_differences(y, doi, predictions, baseline):
    """Use identical DOI resamples for each paired comparison."""
    count = pd.Series(doi).nunique()
    draws = np.random.default_rng(base.SEED).integers(count, size=(1200, count))

    def replicate(p):
        moments = pd.DataFrame(np.column_stack([np.ones(len(y)), y, p, y*y, p*p, y*p]))
        sums = moments.groupby(np.asarray(doi), sort=True).sum().to_numpy()
        n, sy, sp, sy2, sp2, syp = sums[draws].sum(axis=1).T
        return (n*syp-sy*sp) / np.sqrt((n*sy2-sy*sy)*(n*sp2-sp*sp))

    reference = predictions[baseline]
    ref_replicates = replicate(reference)
    ref_correlation = base.metrics(y, reference)["pearson_r"]
    results = []
    for name, p in predictions.items():
        delta = base.metrics(y, p)["pearson_r"] - ref_correlation
        interval = np.nanquantile(replicate(p) - ref_replicates, (0.025, 0.975))
        results.append(dict(model=name, comparator=baseline, delta_r=delta, low95=float(interval[0]), high95=float(interval[1])))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    old = base.read_workbook("historical.xlsx", 6265)
    new = base.read_workbook("recent.xlsx", 1037)
    if set(old.doi_group) & set(new.doi_group):
        raise ValueError("Duplicate DOI across workbooks")
    old_features, old_ids, old_mol = make_features(old)
    new_features, new_ids, new_mol = make_features(new)
    x = {key: pd.concat([old_features[key], new_features[key]], ignore_index=True) for key in old_features}
    y = old[base.LABEL].to_numpy(dtype=np.float64)
    year = pd.to_numeric(old.Year, errors="raise").to_numpy(dtype=np.float64)
    folds = list(GroupKFold(n_splits=5).split(old, groups=old.doi_group))
    if any(set(old.doi_group.iloc[tr]) & set(old.doi_group.iloc[va]) for tr, va in folds):
        raise ValueError("Found DOI leakage in old-table folds")
    temporal = (np.flatnonzero(year < 2024), np.flatnonzero(year == 2024))
    if len(temporal[1]) == 0 or set(old.doi_group.iloc[temporal[0]]) & set(old.doi_group.iloc[temporal[1]]):
        raise ValueError("Invalid or overlapping temporal split")
    external = np.arange(len(old), len(old) + len(new))
    meta = {
        "historical_oof": {"rows": len(old), "dois": old.doi_group.nunique()},
        "historical_2024": {"train_rows": len(temporal[0]), "valid_rows": len(temporal[1]), "valid_dois": old.doi_group.iloc[temporal[1]].nunique()},
        "recent_holdout_repeat": {"rows": len(new), "dois": new.doi_group.nunique(), "previously_evaluated": True},
        "target": base.LABEL, "seed": base.SEED,
        "added_structure_features_per_component": list(DESCRIPTORS),
        "device_columns": DEVICE_CATEGORY + DEVICE_NUMERIC,
        "candidates": CANDIDATES, "fixed_blend_weights": BLENDS,
        "recency_half_life_years": 3,
        "kernel": {"weights_molecule_process_product": [0.65, 0.20, 0.15], "alpha": 0.60},
        "plan": "Frozen five-fold DOI split; evaluate the candidates on 2024 from pre-2024 data; rank by historical CV; then report the same recent holdout. The new workbook's labels are not used for fitting or selecting models.",
    }
    (OUT / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("SPLITS", meta["historical_oof"], meta["historical_2024"], meta["recent_holdout_repeat"], flush=True)
    all_bits = pd.concat([old_mol, new_mol], ignore_index=True)
    predictions = {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        jobs = {workers.submit(evaluate_tree, name, model, feature, weighted, x[feature], y, year, folds, temporal, external): name
                for name, model, feature, weighted in CANDIDATES}
        jobs[workers.submit(evaluate_kernel, x["kernel_process"], all_bits, y, folds, temporal, external)] = "Tanimoto_KRR"
        jobs[workers.submit(load_baselines, old, new, folds, temporal, x["original"], y)] = "baselines"
        for completed in as_completed(jobs):
            name = jobs[completed]
            if name == "baselines":
                predictions.update(completed.result())
            else:
                predictions[name] = completed.result()
    for name, factors in BLENDS.items():
        predictions[name] = tuple(sum(weight * predictions[key][i] for key, weight in factors.items()) for i in range(3))
    for name, results in predictions.items():
        if not all(np.isfinite(values).all() for values in results):
            raise ValueError(f"{name} produced invalid predictions")

    cv_order = sorted(predictions, key=lambda name: base.metrics(y, predictions[name][0])["pearson_r"], reverse=True)
    print("CV_ORDER", cv_order, flush=True)
    meta["selected_by_historical_oof_r"] = cv_order[0]
    new_y = new[base.LABEL].to_numpy(dtype=np.float64)
    forward_y = y[temporal[1]]
    exposure = base.material_exposure(old_ids, new_ids)
    subsets = [
        ("historical_oof", y, old.doi_group.to_numpy(), "Base_CatBoost"),
        ("historical_2024", forward_y, old.doi_group.iloc[temporal[1]].to_numpy(), "Base_CatBoost"),
        ("recent_holdout_repeat", new_y, new.doi_group.to_numpy(), "Base_XGBoost"),
    ]
    tables = [
        old[["source_row", "doi_group", "Year", base.LABEL]].copy(),
        old.iloc[temporal[1]][["source_row", "doi_group", "Year", base.LABEL]].reset_index(drop=True),
        new[["source_row", "doi_group", "Year", base.LABEL]].assign(material_exposure=exposure),
    ]
    tables[0]["fold"] = 0
    for n, (_, va) in enumerate(folds, start=1):
        tables[0].loc[va, "fold"] = n
    scores, deltas, groups = [], [], []
    for k, (split, target, dois, comparator) in enumerate(subsets):
        slice_predictions = {name: predictions[name][k] for name in cv_order}
        for name, pred in slice_predictions.items():
            row = {"split": split, "model": name, "doi_count": len(set(dois)), **base.metrics(target, pred)}
            scores.append(row)
            tables[k][name] = pred
            print("SCORE", json.dumps(row), flush=True)
        deltas.extend({"split": split, **d} for d in bootstrap_differences(target, dois, slice_predictions, comparator))
    for name in cv_order:
        for group in np.unique(exposure):
            keep = exposure == group
            groups.append({
                "model": name, "material_exposure": group, "doi_count": new.loc[keep, "doi_group"].nunique(),
                **base.metrics(new_y[keep], predictions[name][2][keep]),
            })
    for data, file in [
        (pd.DataFrame(scores), "scores.csv"),
        (pd.DataFrame(deltas), "paired_comparisons.csv"),
        (pd.DataFrame(groups), "recent_by_material.csv"),
        (tables[0], "predictions_historical_oof.csv"),
        (tables[1], "predictions_historical_2024.csv"),
        (tables[2], "predictions_recent_repeat.csv"),
    ]:
        data.to_csv(OUT / file, index=False)
    (OUT / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
