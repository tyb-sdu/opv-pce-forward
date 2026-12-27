"""Estimate role-specific PCE contributions inside training-only DOI splits."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lsqr
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

OUT = Path(__file__).resolve().parent
HOLD = OUT.parent
PREVIOUS = HOLD / "multiview"
sys.path.insert(0, str(PREVIOUS))
import extended as previous

e = previous.e
base = e.base
LABEL = base.LABEL
PREDICTORS = {
    "morgan_additive": {"views": ["morgan"], "molecule_id": 5., "penalty": 130., "paper": 0.},
    "cdk_additive": {"views": ["cdk8"], "molecule_id": 6., "penalty": 240., "paper": 0.},
    "multi_additive": {"views": ["morgan", "cdk8", "count3"], "molecule_id": 8., "penalty": 250., "paper": 0.},
    "multi_paper_adjusted": {"views": ["morgan", "cdk8", "count3"], "molecule_id": 7., "penalty": 335., "paper": 16.},
    "multi_with_pair": {"views": ["morgan", "cdk8", "count3"], "molecule_id": 9., "penalty": 260., "paper": 0., "pair": 5.},
    "multi_robust": {"views": ["morgan", "cdk8", "count3"], "molecule_id": 8., "penalty": 250., "paper": 0., "huber": 3.},
    "multi_adaptive_scale": {"views": ["morgan", "cdk8", "count3"], "molecule_id": 9., "penalty": 210., "paper": 0., "scale": True},
}
SECOND_STAGE = {
    "LightGBM_roles": ("LightGBM", "morgan+cdk8", None, 260, 4),
    "LightGBM_roles_residual": ("LightGBM", "morgan+cdk8", "multi_additive", 190, 4),
    "LightGBM_roles_shallow": ("LightGBM", "count3", "multi_with_pair", 210, 2),
    "XGBoost_roles": ("XGBoost", "morgan", None, 240, 5),
    "XGBoost_roles_residual": ("XGBoost", "morgan+cdk8", "multi_robust", 195, 4),
    "XGBoost_roles_shallow": ("XGBoost", "count3", "multi_paper_adjusted", 200, 2),
    "CatBoost_roles": ("CatBoost", "morgan", None, 260, 5),
    "CatBoost_roles_residual": ("CatBoost", "cdk8", "multi_additive", 260, 5),
}
FINGERPRINT_PREFIXES = ("Donor_", "Acceptor_")

def prepare_process(train, test):
    source_train = pd.concat([train.process, train.flags], axis=1)
    source_test = pd.concat([test.process, test.flags], axis=1)
    x, z = e.encode(source_train, source_test, "ElasticNet")
    return sparse.csr_matrix(x * 3), sparse.csr_matrix(z * 3)

def input_block(train, test, role, spec):
    first, second = [], []
    for view in spec["views"]:
        x = train.views[view].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        z = test.views[view].filter(regex=f"^{role}_").to_numpy(dtype=np.float32)
        keep = x.max(axis=0) != x.min(axis=0)
        x, z = x[:, keep], z[:, keep]
        magnitude = np.sqrt((x * x).sum(axis=1).mean())
        if spec.get("scale"):
            importance = np.sqrt(np.sum(x*x, axis=0) / len(x))
            adjusted = np.maximum(importance, .3)**.5
            x, z = x / adjusted, z / adjusted
        level = 10 / (magnitude * np.sqrt(len(spec["views"])))
        first.append(sparse.csr_matrix(x * level))
        second.append(sparse.csr_matrix(z * level))
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    first.append(encoder.fit_transform(train.identities[[role]]) * spec["molecule_id"])
    second.append(encoder.transform(test.identities[[role]]) * spec["molecule_id"])
    return sparse.hstack(first, format="csr"), sparse.hstack(second, format="csr")

def pair_block(train, test, scale):
    src, dst = (e.process_groups(rows, False)[["Pair"]] for rows in (train, test))
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    return encoder.fit_transform(src) * scale, encoder.transform(dst) * scale

def fit_coefficients(matrix, target, alpha, groups, paper_penalty, huber):
    codes = pd.factorize(groups)[0]
    sample_weight = np.ones(len(target))
    for _ in range(4 if huber else 1):
        root_weight = np.sqrt(sample_weight)
        sums = np.bincount(codes, weights=sample_weight)
        if paper_penalty:
            factor = (1 - np.sqrt(paper_penalty / (paper_penalty + sums))) / sums
        else:
            factor = np.zeros_like(sums)

        def paper_correction(vector):
            return vector - root_weight * (
                np.bincount(codes, weights=vector * root_weight) * factor
            )[codes]

        constant = paper_correction(root_weight)
        constant_norm = constant @ constant

        def centered(vector):
            return vector - constant * ((constant @ vector) / constant_norm)

        op = LinearOperator(
            matrix.shape,
            matvec=lambda vector: centered(paper_correction(root_weight * (matrix @ vector))),
            rmatvec=lambda vector: matrix.T @ (root_weight * paper_correction(centered(vector))),
            dtype=np.float64,
        )
        values = lsqr(op, centered(paper_correction(root_weight * target)),
                      damp=np.sqrt(alpha), atol=2e-6, btol=2e-6, iter_lim=400)
        assert values[1] in (1, 2, 4, 5), values[1]
        coefficients = values[0]
        residual = target - matrix @ coefficients
        intercept = constant @ paper_correction(root_weight * residual) / constant_norm
        if huber:
            sample_weight = np.minimum(1, huber / np.maximum(np.abs(residual - intercept), .001))
    return coefficients, intercept

def role_features(train, test):
    assert np.isfinite(train.y).all()
    assert set(train.doi).isdisjoint(test.doi)
    process_train, process_test = prepare_process(train, test)
    output = {}
    for name, spec in PREDICTORS.items():
        a = [process_train]
        b = [process_test]
        for role in ("Donor", "Acceptor"):
            x, z = input_block(train, test, role, spec)
            a.append(x)
            b.append(z)
        if spec.get("pair"):
            x, z = pair_block(train, test, spec["pair"])
            a.append(x)
            b.append(z)
        matrix = sparse.hstack(a, format="csr")
        coef, intercept = fit_coefficients(matrix, train.y, spec["penalty"], train.doi,
                                            spec["paper"], spec.get("huber"))
        points = np.cumsum([0, *[x.shape[1] for x in a]])
        contributions = [x @ coef[start:end] for x, start, end in zip(b, points[:-1], points[1:])]
        output[name] = intercept + np.sum(contributions, axis=0)
        if name in ("cdk_additive", "multi_additive", "multi_paper_adjusted", "multi_robust"):
            for role, value in zip(("process", "donor", "acceptor"), contributions):
                output[name + "_" + role] = value
    return pd.DataFrame(output)

def support_features(train, test):
    origin = e.process_groups(train, False)
    query = e.process_groups(test, False)
    output = {}
    for key in ("Donor", "Acceptor", "Pair"):
        distinct = pd.DataFrame({"key": origin[key], "doi": train.doi}).drop_duplicates()
        counts = distinct.key.value_counts()
        output[f"{key}_known_papers"] = np.log1p(query[key].map(counts).fillna(0))
    return pd.DataFrame(output)

def first_stage(train, other):
    validation = GroupKFold(n_splits=4)
    pieces = []
    for fit_idx, val_idx in validation.split(train.y, groups=train.doi):
        fit_rows = train.slice(fit_idx)
        held_rows = train.slice(val_idx)
        predicted = pd.concat([role_features(fit_rows, held_rows),
                               support_features(fit_rows, held_rows)], axis=1)
        predicted.index = val_idx
        pieces.append(predicted)
    internal = pd.concat(pieces).sort_index()
    assert np.array_equal(internal.index, np.arange(len(train.y)))
    external = pd.concat([role_features(train, other), support_features(train, other)], axis=1)
    assert list(internal.columns) == list(external.columns)
    assert np.isfinite(internal).all().all() and np.isfinite(external).all().all()
    return internal, external

def second_predict(train, other, internal, external, config):
    family, view, anchor, trees, depth = config
    a = e.Features(pd.concat([train.process, internal], axis=1), train.flags, train.identities,
                   train.doi, train.views, train.y)
    b = e.Features(pd.concat([other.process, external], axis=1), other.flags, other.identities,
                   other.doi, other.views, other.y)
    x, z, _, _ = e.matrices(a, b, family, {"view": view, "method": "direct", "params": {}})
    defaults = e.PREV["models"][family]["parameters"].copy()
    if family == "CatBoost":
        defaults.update(iterations=trees, depth=depth)
    else:
        defaults.update(n_estimators=trees, max_depth=depth)
    if family == "LightGBM":
        defaults.update(num_leaves=2**depth, colsample_bytree=.4, min_child_samples=32)
    if family == "XGBoost":
        defaults.update(colsample_bytree=.35)
    model = e.model_for(family, defaults)
    offsets_a, offsets_b = (internal[anchor].to_numpy(), external[anchor].to_numpy()) if anchor else (0, 0)
    e.fit(model, family, x, train.y - offsets_a)
    return np.asarray(model.predict(z), dtype=np.float64).reshape(-1) + offsets_b

def fit_split(block):
    if block >= 0:
        train_index = np.flatnonzero(e.BLOCK != block)
        target_index = np.flatnonzero(e.BLOCK == block)
    else:
        train_index = np.arange(e.N)
        target_index = np.arange(e.N, e.N + len(e.TEST))
    train, test = e.SET.slice(train_index), e.SET.slice(target_index)
    assert set(train.doi).isdisjoint(test.doi)
    if block < 0:
        assert np.isnan(test.y).all()
    train_pred, held_pred = first_stage(train, test)
    print("Features finished", block, flush=True)
    prediction = {name: held_pred[name].to_numpy() for name in PREDICTORS}
    for name, config in SECOND_STAGE.items():
        prediction[name] = second_predict(train, test, train_pred.copy(), held_pred.copy(), config)
        print("Fit",name,block,flush=True)
    assert all(a.shape == (len(test.y),) and np.isfinite(a).all() for a in prediction.values())
    destination = OUT / f"predictions_{block}.npz"
    with destination.with_suffix(".part").open("wb") as f:
        np.savez(f, **prediction)
    destination.with_suffix(".part").replace(destination)

def prior_oof():
    def vector(name):
        values = np.empty(e.N)
        for b in range(3):
            values[e.BLOCK == b] = np.load(PREVIOUS / "folds" / f"{name}.{b}.npy")
        return values
    plan = json.loads((PREVIOUS / "selection.json").read_text())
    return sum(w * vector(name) for name, w in plan["global"].items() if w > 0)

def select():
    candidates = {}
    y = e.SET.y[:e.N]
    for name in (*PREDICTORS, *SECOND_STAGE):
        values = np.empty(e.N)
        for block in range(3):
            with np.load(OUT / f"predictions_{block}.npz") as f:
                values[e.BLOCK == block] = f[name]
        candidates[name] = values
    rows = []
    for name, pred in candidates.items():
        scores = [pearsonr(y[e.BLOCK == b], pred[e.BLOCK == b]).statistic for b in range(3)]
        rows.append({"model": name, "mean_r": np.mean(scores), **{f"r{b}": r for b,r in enumerate(scores)}})
    ranking = pd.DataFrame(rows).sort_values("mean_r", ascending=False)
    ranking.to_csv(OUT / "validation_scores.csv",index=False)
    selected = [*ranking[ranking.model.isin(PREDICTORS)].model.head(2),
                *ranking[ranking.model.isin(SECOND_STAGE)].model.head(4)]
    names = ["Previous_train_ensemble", *selected]
    matrix = np.column_stack([prior_oof(), *[candidates[n] for n in selected]])
    weight = e.learn_weights(matrix, y, .008)
    plan = {
        "selected": selected, "best_internal": ranking.model.iloc[0],
        "weights": dict(zip(names,map(float,weight))),
        "features": PREDICTORS,"stage_two": SECOND_STAGE,
        "data_sha256": e.digest(e.old.SOURCE), "split_sha256": e.digest(HOLD / "split_assignments.csv"),
    }
    out = OUT / "selection.json"
    payload = json.dumps(plan, indent=2, ensure_ascii=False)
    if out.exists():
        assert payload == out.read_text()
    else:
        out.write_text(payload, encoding="utf-8")
    print(ranking.round(6).to_string(index=False),flush=True)
    print("LOCKED", sha256(out.read_bytes()).hexdigest()[:16],flush=True)

def score(y, p):
    return {"n":len(y),"pearson_r":pearsonr(y,p).statistic,"mae_pce_pp":mean_absolute_error(y,p),
            "rmse_pce_pp":root_mean_squared_error(y,p),"r_squared":r2_score(y,p)}

def report():
    plan = json.loads((OUT / "selection.json").read_text())
    assert plan["split_sha256"] == e.digest(HOLD / "split_assignments.csv")
    held = np.load(OUT / "predictions_-1.npz")
    prior = pd.read_csv(PREVIOUS / "test_predictions.csv", encoding="utf-8-sig")
    assert prior.sample_id.equals(e.TEST.sample_id) and prior.doi_group.equals(e.TEST.doi_group)
    assert set(e.TRAIN.doi_group).isdisjoint(prior.doi_group)
    y = e.TEST[LABEL].to_numpy()
    np.testing.assert_allclose(prior[LABEL], y, rtol=0, atol=1e-12)
    prediction = {name: held[name] for name in (*PREDICTORS, *SECOND_STAGE)}
    prediction["Previous_train_ensemble"] = prior.Global_blend.to_numpy()
    prediction["Previous_best"] = prior.New_and_prior_blend.to_numpy()
    prediction["Previous_best_single"] = prior.poly_ridge_350.to_numpy()
    prediction["Role_ensemble"] = sum(prediction[n]*w for n,w in plan["weights"].items())
    prediction["Average_with_previous_best"] = .5*(prediction["Role_ensemble"] + prediction["Previous_best"])
    pd.DataFrame([dict(model=n,**score(y,p)) for n,p in prediction.items()]).sort_values(
        "pearson_r",ascending=False).to_csv(OUT / "test_scores.csv",index=False)
    table = e.TEST[e.old.KEYS+[LABEL]].assign(**prediction)
    table.to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(pd.read_csv(OUT / "test_scores.csv").round(6).to_string(index=False),flush=True)
    print("COMPLETE",flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "validation":
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(fit_split,b) for b in range(3)]
            for future in as_completed(jobs):
                future.result()
        select()
    elif sys.argv[1] == "test":
        assert (OUT/"selection.json").is_file()
        fit_split(-1)
        report()
    else:
        raise ValueError(sys.argv[1])
