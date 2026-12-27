"""Compare new structure and process representations on the same pooled DOI folds."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import re
import time

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR

import improve
import train as base
import train_pooled as pooled


PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "ensemble"
PREVIOUS = PROJECT / "pooled"
SOURCE = pooled.SOURCE
LABEL = base.LABEL
R3_COUNT_SIZE = 768
FEATURE_SIZE = 768
ROLE = ("Donor", "Acceptor")
R3_COUNT = rdFingerprintGenerator.GetMorganGenerator(
    radius=3, fpSize=R3_COUNT_SIZE, includeChirality=True,
)
FEATURE_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=FEATURE_SIZE, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)
STACK_FIELDS = ["Stack_substrate", "Stack_transparent_electrode", "Stack_top_electrode"]
ADDED_CATS = base.CATEGORICAL + improve.DEVICE_CATEGORY + STACK_FIELDS
FINGERPRINT = re.compile(r"(?:Donor|Acceptor)_(?:fp|r3)_\d+$")
BINS = np.array([3, 6, 9, 12, 15, 18], dtype=np.float64)
BLENDS = {
    "Refined_Ensemble": {"Previous_Ensemble": 0.45, "CatBoost_Refined": 0.20, "XGBoost_Refined": 0.15, "MultiKernel_Ridge": 0.15, "MultiKernel_SVR": 0.05},
    "Refined_Ensemble_with_Bands": {"Refined_Ensemble": 0.80, "CatBoost_PCE_Bands": 0.20},
}


def read_inputs():
    df = pd.read_csv(PREVIOUS / "combined_data.csv", encoding="utf-8-sig", keep_default_na=False)
    before = pd.read_csv(PREVIOUS / "predictions_oof.csv", encoding="utf-8-sig")
    manifest = json.loads((PROJECT / "dataset_sources.json").read_text(encoding="utf-8"))
    if len(manifest) != 2 or len(df) != 7310:
        raise ValueError("Unexpected source manifest or combined-table row count")
    stack_text = pd.Series(index=df.index, dtype=object)
    for entry in manifest:
        material = pd.read_excel(
            PROJECT / entry["data"], engine="openpyxl", usecols=["Device_structure_raw"], keep_default_na=False,
        )
        take = df[SOURCE] == entry["workbook"]
        original_row = df.loc[take, "source_excel_row"].to_numpy() - 2
        if set(original_row) != set(range(len(material))):
            raise ValueError("Workbook row mapping has changed")
        stack_text.loc[take] = material.Device_structure_raw.iloc[original_row].to_numpy()
    df["Device_structure_raw"] = stack_text
    df[LABEL] = pd.to_numeric(df[LABEL], errors="coerce")
    data = df.loc[np.isfinite(df[LABEL])].reset_index(drop=True)
    if len(data) != 7302 or len(before) != len(data):
        raise ValueError("The number of labeled records changed")
    for col in ("sample_id", SOURCE, "source_excel_row", "doi_group"):
        if not data[col].equals(before[col]):
            raise ValueError(f"Frozen validation file differs in {col}")
    if not np.allclose(data[LABEL], before[LABEL], rtol=0, atol=1e-10):
        raise ValueError("Frozen validation labels differ from the source records")
    return data, before, manifest


def electrode_data(raw):
    # Keep only explicitly recognized substrate or electrode tokens at stack ends.
    def normalize(piece):
        word = re.sub(r"\s+", "", re.sub(r"\([^)]*\)", "", piece.casefold()))
        return re.sub(r"[-:]*\d+(?:\.\d+)?(?:nm|um|µm|å)$", "", word)

    pieces = [normalize(piece) for piece in str(raw).split("/") if piece.strip()]
    front = pieces[:2] if len(pieces) >= 3 else []
    substrate = {"glass": "glass", "quartz": "quartz", "pet": "pet", "pen": "pen", "pi": "polyimide"}
    transparent = {"ito": "ito", "fto": "fto", "izo": "izo", "azo": "azo", "agnw": "agnw"}
    top = {"ag": "ag", "al": "al", "au": "au", "cu": "cu", "carbon": "carbon"}
    return (
        next((substrate[part] for part in front if part in substrate), base.MISSING),
        next((transparent[part] for part in front if part in transparent), base.MISSING),
        top.get(pieces[-1], base.MISSING) if front else base.MISSING,
    )


def feature_engineering(data, process, descriptors):
    stack = pd.DataFrame(data.Device_structure_raw.map(electrode_data).tolist(), columns=STACK_FIELDS).astype(object)
    ratio = process.DA_ratio_num.where(process.DA_ratio_num > 0)
    total = process.Blend_concentration_mg_ml.where(process.Blend_concentration_mg_ml > 0)
    speed = process.Spin_last_rpm.where(process.Spin_last_rpm > 0)
    fraction = 1 / (1 + ratio)
    recipes = pd.DataFrame({
        "recipe_donor_mg_ml_from_total": total * (1 - fraction),
        "recipe_acceptor_mg_ml_from_total": total * fraction,
        "recipe_concentration_per_sqrt_spin": total / np.sqrt(speed),
    })
    for key in ("logp", "mol_weight", "tpsa", "fraction_sp3", "rotatable", "aromatic_rings"):
        donor = descriptors[f"Donor_2d_{key}"]
        acceptor = descriptors[f"Acceptor_2d_{key}"]
        recipes[f"DA_absdiff_{key}"] = (donor - acceptor).abs()
    return stack, recipes


@lru_cache(maxsize=None)
def new_fingerprints(smiles):
    if pd.isna(smiles):
        return np.zeros(R3_COUNT_SIZE, dtype=np.float32), np.zeros(FEATURE_SIZE, dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Cannot parse a canonical SMILES generated by RDKit")
    counts = np.log1p(R3_COUNT.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    features = FEATURE_MORGAN.GetFingerprintAsNumPy(mol).astype(np.float32)
    return counts, features


def enriched_features(data):
    process, binary, ids, _ = base.featurize(data)
    descriptors, _ = improve.structure_features(ids)
    device = improve.device_context(data)
    stack, interactions = feature_engineering(data, process, descriptors)
    all_process = pd.concat([process, device, stack], axis=1)
    full_bits = []
    kernels = {}
    for role in ROLE:
        values = [new_fingerprints(value) for value in ids[role]]
        counts, feat_bits = (np.stack(items) for items in zip(*values))
        full_bits.append(pd.DataFrame(counts, columns=[f"{role}_r3_{i}" for i in range(R3_COUNT_SIZE)]))
        kernels[role] = [
            binary.filter(regex=fr"^{role}_fp_\d+$").to_numpy(dtype=np.float32),
            counts, feat_bits,
        ]
    framing = pd.concat([all_process, binary, descriptors, interactions, *full_bits], axis=1)
    return framing, all_process, kernels, ids


def transform(columns, categorical):
    bit = [c for c in columns if FINGERPRINT.fullmatch(c)]
    numeric = [c for c in columns if c not in categorical and not FINGERPRINT.fullmatch(c)]
    return improve.preprocess(categorical, numeric, bit)


def fit_tabular(model_name, features, target, doi, folds):
    started = time.monotonic()
    print(f"RUNNING {model_name}", flush=True)
    category = [col for col in ADDED_CATS if col in features.columns]
    bit_cols = [col for col in features.columns if FINGERPRINT.fullmatch(col)]
    ncols = [col for col in features.columns if not FINGERPRINT.fullmatch(col)]
    result = np.full(len(target), np.nan)
    for tr, va in folds:
        train = features.iloc[tr]
        valid = features.iloc[va]
        y = target[tr]
        train_bit = train[bit_cols].to_numpy()
        columns = ncols + [col for col, varies in zip(bit_cols, train_bit.max(axis=0) != train_bit.min(axis=0)) if varies]
        train, valid = train[columns], valid[columns]
        if model_name == "CatBoost_PCE_Bands":
            levels = np.digitize(y, BINS)
            model = CatBoostClassifier(
                iterations=580, depth=6, learning_rate=0.075, loss_function="MultiClass",
                random_seed=base.SEED, thread_count=base.THREADS, verbose=False, allow_writing_files=False,
            )
            model.fit(train, levels, cat_features=category)
            means = np.array([y[levels == cls].mean() for cls in model.classes_])
            result[va] = model.predict_proba(valid) @ means
        elif model_name == "XGBoost_Refined":
            converter = transform(train.columns, category)
            train_matrix = converter.fit_transform(train).astype(np.float32)
            valid_matrix = converter.transform(valid).astype(np.float32)
            model = base.model_for("XGBoost")
            model.set_params(n_estimators=680, max_depth=6, min_child_weight=5, colsample_bytree=0.55)
            model.fit(train_matrix, y)
            result[va] = model.predict(valid_matrix)
        else:
            model = base.model_for("CatBoost")
            model.set_params(iterations=820, depth=7, learning_rate=0.055)
            weight = None
            if model_name == "CatBoost_DOI_Weighted":
                group_count = pd.Series(doi[tr]).value_counts()
                weight = 1 / np.sqrt(group_count.loc[doi[tr]].to_numpy(dtype=np.float64))
                weight /= weight.mean()
            model.fit(train, y, cat_features=category, sample_weight=weight)
            result[va] = model.predict(valid)
    print(f"FITTED {model_name} {time.monotonic() - started:.1f}s", flush=True)
    return {model_name: result}


def tanimoto(matrix):
    bits = np.ascontiguousarray(matrix, dtype=np.float32)
    dot = bits @ bits.T
    norms = np.einsum("ij,ij->i", bits, bits)
    denom = np.maximum(norms[:, None] + norms[None, :] - dot, np.float32(1e-7))
    np.divide(dot, denom, out=dot)
    return dot


def fit_kernels(proc, arrays, target, folds):
    start = time.monotonic()
    print("RUNNING MultiKernel_Ridge and MultiKernel_SVR", flush=True)
    similarities = {}
    for role in ROLE:
        first, second, third = arrays[role]
        combined = tanimoto(first)
        combined *= 0.40
        combined += 0.40 * tanimoto(second)
        combined += 0.20 * tanimoto(third)
        similarities[role] = combined
    donor, acceptor = (similarities[role] for role in ROLE)
    pair = donor * acceptor
    molecular = 0.30 * donor + 0.34 * acceptor + 0.36 * pair
    molecular *= 0.67
    molecular += 0.05 * (pair ** 3)
    del donor, acceptor, similarities, pair
    keys = ("MultiKernel_Ridge", "MultiKernel_SVR")
    result = {name: np.full(len(target), np.nan) for name in keys}
    cats = [col for col in proc.columns if col in ADDED_CATS]
    for fold, (tr, va) in enumerate(folds, start=1):
        conv = transform(proc.columns, cats)
        train = np.clip(conv.fit_transform(proc.iloc[tr]).astype(np.float32), -6, 6)
        valid = np.clip(conv.transform(proc.iloc[va]).astype(np.float32), -6, 6)

        def gram(rows, matrix):
            mol = molecular[np.ix_(rows, tr)]
            p = rbf_kernel(matrix, train, gamma=0.05)
            return mol + 0.17 * p + 0.11 * (mol / 0.72) * p

        train_gram = gram(tr, train)
        valid_gram = gram(va, valid)
        y = target[tr]
        reg = train_gram.copy(order="F")
        reg.flat[::len(tr) + 1] += 0.40
        factor = cho_factor(reg, overwrite_a=True, check_finite=False)
        dual = cho_solve(factor, y - y.mean(), check_finite=False)
        result["MultiKernel_Ridge"][va] = valid_gram @ dual + y.mean()
        model = SVR(kernel="precomputed", epsilon=0.55, C=8.0, tol=0.004, cache_size=512)
        model.fit(train_gram, y)
        result["MultiKernel_SVR"][va] = model.predict(valid_gram)
        print(f"KERNEL_FOLD {fold}/5", flush=True)
    print(f"FITTED kernels {time.monotonic() - start:.1f}s", flush=True)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    data, before, source = read_inputs()
    target = data[LABEL].to_numpy(dtype=np.float64)
    doi = data.doi_group.to_numpy()
    features, process, kernels, ids = enriched_features(data)
    folds, assigned, _, _ = pooled.prepare_splits(data, ids)
    if not np.array_equal(assigned, before.fold.to_numpy()):
        raise ValueError("The DOI folds differ from the previous run")
    specs = {
        "input_workbooks": source, "n": len(data), "doi_count": len(set(doi)),
        "seed": base.SEED, "reference": "pooled, exactly the same five held-out DOI groups",
        "r3_count": {"radius": 3, "size": R3_COUNT_SIZE}, "feature_morgan": {"radius": 2, "size": FEATURE_SIZE},
        "PCE_bands": BINS.tolist(), "fixed_blends": BLENDS, "recipe_fields": ["D/A concentrations derived from mass ratio and total", "concentration divided by sqrt(spin speed)"],
        "stack_fields": STACK_FIELDS, "extra_data_sources": [],
        "validation_notes": "The formulas and model settings were fixed for this comparison. Scores use the same cross-validation folds as the preceding experiments.",
    }
    (OUT / "run_metadata.json").write_text(json.dumps(specs, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    base_prediction = before.Ensemble.to_numpy(dtype=np.float64)
    predictions = {"Previous_Ensemble": base_prediction}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(fit_tabular,name,features,target,doi,folds) for name in (
                "CatBoost_Refined", "CatBoost_DOI_Weighted", "XGBoost_Refined", "CatBoost_PCE_Bands",
            )
        ]
        jobs.append(pool.submit(fit_kernels,process,kernels,target,folds))
        for job in as_completed(jobs):
            for name,pred in job.result().items():
                if not np.isfinite(pred).all():
                    raise ValueError(f"Non-finite validation prediction for {name}")
                predictions[name] = pred
                print("PARTIAL", name, json.dumps(base.metrics(target,pred)), flush=True)
    for name, components in BLENDS.items():
        predictions[name] = sum(w * predictions[key] for key,w in components.items())
    bands = {
        "PCE_LT5": target < 5,
        "PCE_5_TO_10": (target >= 5) & (target < 10),
        "PCE_10_TO_15": (target >= 10) & (target < 15),
        "PCE_GE15": target >= 15,
    }
    prediction_table = before[["sample_id", SOURCE, "source_excel_row", "doi_group", LABEL, "fold", "material_exposure"]].copy()
    scores, folds_out, subgroups = [], [], []
    for name,pred in predictions.items():
        prediction_table[name] = pred
        low, high = base.bootstrap_pearson_by_doi(target, pred, doi)
        scores.append({"model": name, **base.metrics(target,pred), "pearson_lo95": low, "pearson_hi95": high})
        for key, mask in bands.items():
            subgroups.append({"model": name, "group": key, **base.metrics(target[mask],pred[mask])})
        for key in sorted(before.material_exposure.unique()):
            mask = before.material_exposure.eq(key).to_numpy()
            subgroups.append({"model": name, "group": key, **base.metrics(target[mask],pred[mask])})
        for fold,(_,va) in enumerate(folds,start=1):
            folds_out.append({"model": name, "fold": fold, **base.metrics(target[va],pred[va])})
    paired = improve.bootstrap_differences(target, doi, predictions, "Previous_Ensemble")
    ranked = pd.DataFrame(scores).sort_values("pearson_r", ascending=False)
    for table, name in [
        (ranked,"scores.csv"), (pd.DataFrame(paired),"paired_delta_r.csv"),
        (pd.DataFrame(folds_out),"scores_each_fold.csv"), (pd.DataFrame(subgroups),"scores_by_group.csv"),
        (prediction_table,"predictions_oof.csv"),
    ]:
        table.to_csv(OUT / name, index=False,encoding="utf-8-sig")
    print(ranked[["model","pearson_r","mae_pce_pp","rmse_pce_pp","bias_pce_pp"]].to_string(index=False), flush=True)
    print("DONE",flush=True)


if __name__ == "__main__":
    main()
