"""Compare Morgan with CDK on the original saved OPV splits."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
HOLD = OUT.parent
SOURCE = HOLD / "stratified_extended"
sys.path.insert(0, str(SOURCE))
from compare_more import (CONFIGURATIONS, PRIOR_PARAMS, SEEDS, SAMPLES, Y, base, core, e,
                          features, metric, obtain_indices, predict)

MODEL_PAIRS = {
    "ExtraTrees": ("ExtraTrees_CDK", "ExtraTrees_CDK"),
    "HistGBR": ("HistGBR_CDK", "HistGBR_CDK"),
    "RandomForest": ("RandomForest_CDK", "RandomForest_CDK"),
    "LightGBM": ("LightGBM_CDK", "LightGBM_CDK"),
    "CatBoost": ("CatBoost_CDK", "CatBoost_CDK"),
    "ElasticNet": ("ElasticNet_CDK", "ElasticNet_CDK"),
    "RoleRidge": ("CDK_role_ridge", None),
}

def fixed_split(seed):
    if seed == -1:
        return np.arange(e.N), np.arange(e.N, len(Y))
    return obtain_indices(seed)

def path_for(name, seed):
    return OUT / "morgan_predictions" / f"{name}.{seed}.npy"

def fit_one(job):
    name, seed = job
    path = path_for(name, seed)
    if path.exists():
        return
    a, b = fixed_split(seed)
    train, test = features(a, b)
    begin = time.monotonic()
    cfg = MODEL_PAIRS[name][1]
    if cfg is None:
        settings = dict(PRIOR_PARAMS, donor="morgan", acceptor="morgan")
        raw = core.predict(train, test, a, b, settings)
    else:
        settings = dict(CONFIGURATIONS[cfg], view="morgan")
        raw = predict(settings, train, test)
    result = np.asarray(raw, dtype=float).reshape(-1)
    assert result.shape == (len(b),) and np.isfinite(result).all()
    with path.with_suffix(".part").open("wb") as stream:
        np.save(stream, result)
    path.with_suffix(".part").replace(path)
    print(f"FIT {name} seed {seed} seconds {time.monotonic()-begin:.1f}", flush=True)

def reports():
    rows = []
    by_group = []
    for seed in SEEDS:
        _, b = fixed_split(seed)
        ref = pd.read_csv(SOURCE / f"test_predictions_{seed}.csv", encoding="utf-8-sig")
        assert len(ref) == len(b) == 1461
        assert ref.sample_id.equals(SAMPLES.sample_id.iloc[b].reset_index(drop=True))
        assert ref.doi_group.equals(SAMPLES.doi_group.iloc[b].reset_index(drop=True))
        np.testing.assert_allclose(ref[base.LABEL], Y[b], rtol=0, atol=1e-12)
        if seed == 42:
            assert (int(ref.train_DOI.sum()), int(ref.train_pair.sum()), int(ref.train_DOI_and_pair.sum())) == (1448, 1342, 1317)
        new_columns = {}
        for name, (cdk_column, _) in MODEL_PAIRS.items():
            cdk = ref[cdk_column].to_numpy(dtype=float)
            mg = np.load(path_for(name, seed))
            if name == "CatBoost":
                np.testing.assert_allclose(mg, ref.CatBoost_Morgan, rtol=0, atol=1e-10)
            for kind, v in (("CDK", cdk), ("Morgan", mg)):
                rows.append(dict(model=name, fingerprint=kind, seed=seed, **metric(Y[b],v)))
                new_columns[f"{name}_{kind}"] = v
                if name in ("ExtraTrees", "HistGBR", "RandomForest", "LightGBM"):
                    pair = ref.train_pair.to_numpy()
                    for label, mask in (("seen pair", pair), ("unseen pair", ~pair)):
                        by_group.append(dict(model=name, fingerprint=kind, seed=seed, group=label,
                                             **metric(Y[b][mask], v[mask])))
        ref[[*SAMPLES.columns, base.LABEL, "train_DOI", "train_pair", "train_DOI_and_pair"]].assign(
            **new_columns).to_csv(OUT / f"paired_predictions_{seed}.csv", index=False, encoding="utf-8-sig")

    scores = pd.DataFrame(rows).sort_values(["model", "seed", "fingerprint"])
    scores.to_csv(OUT / "paired_scores.csv", index=False)
    subgroup = pd.DataFrame(by_group)
    subgroup.to_csv(OUT / "pair_subgroup_by_seed.csv", index=False)
    summary = scores.groupby(["model", "fingerprint"]).agg(
        mean_r=("pearson_r", "mean"), min_r=("pearson_r", "min"), max_r=("pearson_r", "max"),
        std_r=("pearson_r", "std"), mean_mae_pp=("mae_pce_pp", "mean"),
        mean_rmse_pp=("rmse_pce_pp", "mean"), mean_R2=("r_squared", "mean"),
    ).unstack("fingerprint")
    summary.columns = ["_".join(labels) for labels in summary.columns]
    summary["delta_mean_r_Morgan_minus_CDK"] = summary.mean_r_Morgan-summary.mean_r_CDK
    summary.sort_values("mean_r_Morgan", ascending=False).to_csv(OUT / "paired_summary.csv")
    print(summary[["mean_r_CDK", "mean_r_Morgan", "delta_mean_r_Morgan_minus_CDK",
                   "min_r_Morgan", "max_r_Morgan", "mean_mae_pp_Morgan", "mean_R2_Morgan"]]
          .sort_values("mean_r_Morgan", ascending=False).round(6).to_string(), flush=True)
    print("MAIN SEED",scores[scores.seed.eq(42)].round(6).to_string(index=False),sep="\n",flush=True)

    _, held = fixed_split(-1)
    prior = pd.read_csv(HOLD / "cdk" / "test_predictions.csv", encoding="utf-8-sig")
    assert prior.sample_id.equals(SAMPLES.sample_id.iloc[held].reset_index(drop=True))
    mg = np.load(path_for("ExtraTrees", -1))
    cdk = prior["CDK-path8:ExtraTrees"].to_numpy(dtype=float)
    pd.DataFrame([dict(fingerprint=f, **metric(Y[held],p)) for f,p in (("Morgan",mg),("CDK",cdk))]).to_csv(
        OUT / "extra_trees_doi_reference.csv", index=False)
    SAMPLES.iloc[held].assign(PCE=Y[held],Morgan=mg,CDK=cdk).to_csv(
        OUT / "extra_trees_doi_predictions.csv",index=False,encoding="utf-8-sig")
    print("DOI ExtraTrees",{f:metric(Y[held],p) for f,p in (("Morgan",mg),("CDK",cdk))},flush=True)
    print("COMPLETE",flush=True)

def main():
    (OUT / "morgan_predictions").mkdir(exist_ok=True)
    core.prepare_data()
    settings = {
        "seeds":SEEDS, "original_feature_set":e.old.INPUTS,
        "replaced_features":"Two CDK 8-bond binary fingerprints replaced with two Morgan radius-2 chirality-aware binary fingerprints; 1024 bits per molecule",
        "original_split_hashes":{seed:e.digest(HOLD/"stratified"/"splits"/f"assignment_{seed}.csv") for seed in SEEDS},
        "doi_split_hash":e.digest(HOLD/"split_assignments.csv"),
        "source_hash":e.digest(e.old.SOURCE), "models":MODEL_PAIRS,
    }
    (OUT / "plan.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    jobs = [(n,s) for s in SEEDS for n in MODEL_PAIRS]
    jobs.append(("ExtraTrees",-1))
    np.random.default_rng(42).shuffle(jobs)
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(fit_one, job):job for job in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                raise RuntimeError(futures[future]) from exc
    reports()

if __name__ == "__main__":
    main()
