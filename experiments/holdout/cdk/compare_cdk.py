"""Run a matched fingerprint comparison on the frozen OPV holdout."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
HOLDOUT = ROOT.parent
TUNING = HOLDOUT / "tuning"
sys.path.insert(0, str(TUNING))
from search import FAMILIES, base, old, encode, fit, model_for
from refit import frozen_choices

VARIANTS = ("CDK-path7", "CDK-path8", "CDK-ECFP4")
SIZE = base.FP_SIZE
ORIGINAL = "Morgan"

def file_hash(path):
    with path.open("rb") as content:
        return sha256(content.read()).hexdigest()

def load_data():
    train, test = old.read_frames()
    settings = json.loads((HOLDOUT / "estimators" / "experiment.json").read_text())
    assert file_hash(old.SOURCE) == settings["source_sha256"]
    assert file_hash(HOLDOUT / "split_assignments.csv") == settings["original_split_sha256"]
    keys = old.KEYS
    baseline = pd.read_csv(TUNING / "test_predictions.csv", encoding="utf-8-sig", keep_default_na=False)
    assert test[keys].equals(baseline[keys])
    np.testing.assert_allclose(test[base.LABEL], baseline[base.LABEL], rtol=0, atol=1e-12)
    return train, test, baseline

def make_inputs(data):
    process, molecular, structures, _ = base.featurize(data[old.INPUTS])
    assert not structures.isna().any().any()
    assert set(structures.columns) == {"Donor", "Acceptor"}
    fingerprints = [f"{role}_fp_{i}" for role in ("Donor", "Acceptor") for i in range(SIZE)]
    numeric = pd.concat([process, molecular.loc[:, base.POLYMER]], axis=1)
    morgan = pd.concat([numeric, molecular.loc[:, fingerprints]], axis=1)
    expected = old.featurize(data)
    assert list(morgan.columns) == list(expected.columns) and morgan.equals(expected)
    return morgan, fingerprints, structures

def fingerprint_tables(data):
    morgan, columns, structures = make_inputs(data)
    ordered_smiles = sorted(set(structures.to_numpy().ravel()))
    smiles_index = {smiles: index for index, smiles in enumerate(ordered_smiles)}
    smiles_file = ROOT / "molecule_index.tsv"
    smiles_file.write_text("".join(f"{i}\t{s}\n" for i, s in enumerate(ordered_smiles)), encoding="utf-8")
    output = ROOT / "fingerprints.tsv"
    args = [str(ROOT / "deps/java17/bin/java"), "-Xmx2g", "-cp",
            f"{ROOT}:{ROOT / 'deps/lib/*'}", "MakeFingerprints",
            str(smiles_file), str(output)]
    subprocess.run(args, check=True, cwd=ROOT)
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(ordered_smiles)
    bits = np.empty((len(VARIANTS),len(lines),SIZE), dtype=np.uint8)
    for i, line in enumerate(lines):
        index, *fingerprints = line.split("\t")
        assert int(index) == i and len(fingerprints) == len(VARIANTS)
        for j, fp in enumerate(fingerprints):
            assert len(fp) == SIZE and set(fp) == {"0","1"}
            bits[j,i] = np.frombuffer(fp.encode("ascii"), dtype=np.uint8) - ord("0")
    donor = structures.Donor.map(smiles_index).to_numpy()
    acceptor = structures.Acceptor.map(smiles_index).to_numpy()
    non_fp = morgan.drop(columns=columns)
    tables = {}
    diagnostics = {}
    for j, name in enumerate(VARIANTS):
        matrices = np.concatenate([bits[j,donor],bits[j,acceptor]], axis=1)
        tables[name] = pd.concat([non_fp, pd.DataFrame(matrices,columns=columns)], axis=1)
        assert tables[name].columns.equals(morgan.columns)
        diagnostics[name] = {
            "unique_bit_vectors": int(np.unique(bits[j],axis=0).shape[0]),
            "min_active_bits": int(bits[j].sum(axis=1).min()),
            "median_active_bits": float(np.median(bits[j].sum(axis=1))),
            "max_active_bits": int(bits[j].sum(axis=1).max()),
        }
    diagnostics[ORIGINAL] = {
        role: float(np.median(morgan[[f"{role}_fp_{i}" for i in range(SIZE)]].sum(axis=1)))
        for role in ("Donor","Acceptor")
    }
    print("Fingerprint audit", len(ordered_smiles), json.dumps(diagnostics), flush=True)
    return tables, morgan, diagnostics, len(ordered_smiles)

def prediction(variant, name, params, train, test, truth):
    started = time.monotonic()
    matrix_kind = {"ExtraTrees": "XGBoost", "Ridge": "ElasticNet"}.get(name,name)
    train_x, test_x = encode(train,test,matrix_kind)
    model = model_for(name,params)
    fit(model,name,train_x,truth)
    result = np.asarray(model.predict(test_x), dtype=float).reshape(-1)
    assert result.shape == (len(test),) and np.isfinite(result).all()
    print(f"{variant} {name} fitted in {time.monotonic()-started:.1f}s", flush=True)
    return variant, name, result

def fit_and_evaluate(train, test, baseline, tables, morgan, choices):
    # Refit the leading Morgan baselines to verify that the matched feature pipeline reproduces the saved predictions.
    all_tables = {ORIGINAL:morgan, **tables}
    train_labels = train[base.LABEL].to_numpy(dtype=float)
    n_train = len(train)
    jobs = {}
    results = {v: {} for v in all_tables}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for variant, tbl in all_tables.items():
            full = FAMILIES if variant != ORIGINAL else ("GBRT","XGBoost","LightGBM")
            for name in full:
                params = choices["models"][name]["parameters"]
                future = pool.submit(prediction,variant,name,params,tbl.iloc[:n_train],
                                     tbl.iloc[n_train:].reset_index(drop=True),train_labels)
                jobs[future] = (variant,name)
        for future in as_completed(jobs):
            try:
                variant,name,result = future.result()
            except Exception as error:
                raise RuntimeError(f"Fit failed for {jobs[future]}") from error
            results[variant][name] = result
    for name,result in results[ORIGINAL].items():
        np.testing.assert_allclose(result,baseline[name],rtol=1e-8,atol=1e-8)
    print("Matched Morgan refits agree with saved predictions", flush=True)
    for name in FAMILIES:
        results[ORIGINAL][name] = baseline[name].to_numpy(dtype=float)
    for variant, values in results.items():
        values["Blend"] = sum(values[name]*weight for name, weight in choices["ensemble"].items())
    np.testing.assert_allclose(results[ORIGINAL]["Blend"],baseline["Blend"],rtol=1e-10,atol=1e-10)

    y = test[base.LABEL].to_numpy(dtype=float)
    records = []
    output = test[old.KEYS+[base.LABEL]].copy()
    for variant, values in results.items():
        for name in (*FAMILIES,"Blend"):
            pred = values[name]
            row = dict(fingerprint=variant, model=name, **base.metrics(y,pred))
            verify = [pearsonr(y,pred).statistic, mean_absolute_error(y,pred),
                      root_mean_squared_error(y,pred), r2_score(y,pred)]
            np.testing.assert_allclose(verify,[row[k] for k in ("pearson_r","mae_pce_pp","rmse_pce_pp","r_squared")],rtol=0,atol=1e-10)
            records.append(row)
            output[f"{variant}:{name}"] = pred
    scores = pd.DataFrame(records)
    output.to_csv(ROOT/"test_predictions.csv",index=False,encoding="utf-8-sig")
    scores.to_csv(ROOT/"test_scores.csv",index=False)
    summary = scores.pivot(index="model",columns="fingerprint",values="pearson_r").reindex(
        index=[*FAMILIES,"Blend"],columns=list(all_tables))
    print("Pearson r")
    print(summary.round(6).to_string())
    print("MAE (PCE percentage points)")
    print(scores.pivot(index="model",columns="fingerprint",values="mae_pce_pp").reindex_like(summary).round(6).to_string())
    return scores, results

def paired_intervals(test, results):
    y = test[base.LABEL].to_numpy(dtype=float)
    labels,doi = pd.factorize(test.doi_group)
    count = len(doi)
    assert count == 136
    weights = np.random.default_rng(42).multinomial(count,np.full(count,1/count),size=5000)
    def sample(p):
        columns = [np.ones_like(y),y,p,y*y,p*p,y*p,np.abs(y-p)]
        grouped = np.column_stack([np.bincount(labels,weights=c,minlength=count) for c in columns])
        n,sx,sy,ssx,ssy,sxy,sae = (weights @ grouped).T
        return np.array([(n*sxy-sx*sy)/np.sqrt((n*ssx-sx*sx)*(n*ssy-sy*sy)),sae/n])
    outputs = []
    for name in (*FAMILIES,"Blend"):
        ref = sample(results[ORIGINAL][name])
        for variant in VARIANTS:
            diff = sample(results[variant][name])-ref
            limits = np.quantile(diff,[.025,.975],axis=1).T
            outputs.append(dict(fingerprint=variant,model=name,
                                r_low=limits[0,0],r_high=limits[0,1],
                                mae_low=limits[1,0],mae_high=limits[1,1]))
    df = pd.DataFrame(outputs)
    df.to_csv(ROOT/"test_paired_intervals.csv",index=False)
    print("XGBoost intervals for CDK minus Morgan")
    print(df[df.model.eq("XGBoost")].round(5).to_string(index=False))

def main():
    train,test,baseline = load_data()
    choices = frozen_choices()
    full = pd.concat([train,test],ignore_index=True)
    tables,morgan,diagnostics,molecule_count = fingerprint_tables(full)
    scores,results = fit_and_evaluate(train,test,baseline,tables,morgan,choices)
    paired_intervals(test,results)
    metadata = {
        "train":len(train), "test":len(test), "unique_canonical_molecules":molecule_count,
        "input_columns":old.INPUTS,"verified_predictions":len(scores)*len(test),
        "fingerprint_bits_per_molecule":SIZE,"cdk_version":"2.13",
        "cdk_algorithms":{"CDK-path7":"Fingerprinter(1024,7)","CDK-path8":"Fingerprinter(1024,8)",
                          "CDK-ECFP4":"CircularFingerprinter(CLASS_ECFP4,1024), SMILES stereo parsing"},
        "cdk_sha256":file_hash(ROOT/"deps/maven-SHA256SUMS"),
        "split_sha256":file_hash(HOLDOUT/"split_assignments.csv"),
        "model_settings_sha256":file_hash(TUNING/"selected.json"),
        "diagnostics":diagnostics,
        "test_intervals":"5000 paired DOI bootstrap draws, descriptive, 95%, no multiplicity adjustment",
        "source_sha256":file_hash(old.SOURCE),
    }
    (ROOT/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("COMPLETE",flush=True)

if __name__ == "__main__":
    main()
