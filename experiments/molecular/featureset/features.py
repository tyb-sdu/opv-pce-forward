"""Common inputs and scoring for feature selection inside the fixed training set."""
import json
import itertools
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import pearsonr

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from prepare import extra_trees_params, base, fit_context

GROUPS = {
    "Q": ["Device_structure_type"],
    "M": ["ETL_material", "HTL_material"],
    "L": ["ETL_thickness_nm","HTL_thickness_nm","ETL_concentration_mg_ml","HTL_concentration_mg_ml"],
    "A": ["Device_area_cm2"],
    "C": ["Donor_concentration_mg_ml","Acceptor_concentration_mg_ml"],
    "V": ["Solvent_vapor_annealing","Solvent_vapor_annealing_time_s","Vac_annealing_time_h"],
    "R": ["RMS_rough_blends_nm"],
}
STANDARD = "QMLACV"
CATEGORY = {"Device_structure_type","ETL_material","HTL_material","Solvent_vapor_annealing"}
DROP = {
    "flags":base.POLYMER,
    "additive":["Additive","Additive_ratio_vol_percent"],
    "spin":["Spin_first_rpm","Spin_last_rpm","Spin_stage_count"],
    "heat":["Annealing_temperature_c","Annealing_time_min"],
    "film":["Active_layer_thickness_nm"],
    "blend":["Blend_concentration_mg_ml"],
    "solvent":["Solvent"],
    "ratio":["DA_ratio_num"],
}
ROLES = {"Morgan": ["md","ma"], "Chemprop":["cd","ca"],
         "Joint":["md","ma","cd","ca"], "MorganD_ChemA":["md","ca"],
         "ChemD_MorganA":["cd","ma"], "process_only":[]}
TRAIN = np.load(ROOT / "inputs_and_split.npz")
A, B = TRAIN["a"], TRAIN["b"]
SHARED = pd.read_pickle(ROOT / "process_and_flags.pkl")
EXTRA = pd.read_pickle(OUT / "extra.pkl")
MORGAN = np.load(OUT / "morgan.npy",mmap_mode="r")
PARTS = []

def extras_frame():
    e = EXTRA.copy()
    ratio = SHARED.DA_ratio_num
    mass = SHARED.Blend_concentration_mg_ml
    frac = ratio / (1 + ratio)
    e["donor_mass_fraction"] = frac
    e["estimated_donor_conc"] = mass * frac
    e["estimated_acceptor_conc"] = mass * (1 - frac)
    e["rpm_ratio"] = SHARED.Spin_last_rpm / SHARED.Spin_first_rpm.where(SHARED.Spin_first_rpm.gt(0))
    e["thermal_product"] = SHARED.Annealing_temperature_c * SHARED.Annealing_time_min
    e["log_area"] = np.log(e.Device_area_cm2.where(e.Device_area_cm2.gt(0)))
    return e

DERIVED = extras_frame()
GROUPS["X"] = ["donor_mass_fraction","estimated_donor_conc","estimated_acceptor_conc",
               "rpm_ratio","thermal_product"]

def extra_transform(names, i, j):
    cols = [c for c in names if c in CATEGORY]
    numeric = [c for c in names if c not in CATEGORY]
    trans = ColumnTransformer([
        ("numbers",make_pipeline(SimpleImputer(strategy="median",add_indicator=True,
                                                keep_empty_features=True),StandardScaler()),numeric),
        ("text",OneHotEncoder(min_frequency=3,handle_unknown="ignore",sparse_output=False),cols)
    ])
    return (trans.fit_transform(DERIVED.iloc[i][names]).astype("float32"),
            trans.transform(DERIVED.iloc[j][names]).astype("float32"))

def feature_blocks(i, j, z0, z1, refine=False):
    blocks = {}
    bits = {"md":(MORGAN[i,:1024],MORGAN[j,:1024]),"ma":(MORGAN[i,1024:],MORGAN[j,1024:]),
            "cd":(z0[:,:128],z1[:,:128]),"ca":(z0[:,128:],z1[:,128:])}
    for key,(first,second) in bits.items():
        keep = np.ptp(first, axis=0) != 0
        blocks[key] = first[:,keep], second[:,keep]
    for key,names in GROUPS.items():
        blocks[key] = extra_transform(names,i,j)
    for omit in ["none", *(DROP if refine else [])]:
        cols = SHARED.drop(columns=DROP.get(omit,[]))
        blocks[omit] = tuple(x.astype("float32") for x in fit_context(cols,i,j))
    return blocks

def inner_partitions(refine=False):
    global PARTS
    PARTS = []
    seen = []
    for k in range(3):
        with np.load(OUT/f"inner_{k}.npz") as slot:
            i, j, order = slot["fit"],slot["valid"],slot["order"]
            assert np.array_equal(order,A)
            assert not np.intersect1d(i,j).size
            assert np.array_equal(np.sort(np.r_[i,j]), A)
            lookup = pd.Index(order)
            z0, z1 = (slot["embeddings"][lookup.get_indexer(ix)] for ix in (i,j))
        blocks = feature_blocks(i,j,z0,z1,refine)
        PARTS.append((blocks,TRAIN["y"][i],TRAIN["y"][j]))
        seen.extend(j)
    assert np.array_equal(np.sort(seen), A)

def outer_blocks():
    with np.load(ROOT / "chemprop_embeddings.npz") as z:
        blocks = feature_blocks(A,B,z["train"],z["test"],True)
    np.testing.assert_allclose(blocks["none"][0],TRAIN["process_train"],atol=1e-6)
    np.testing.assert_allclose(blocks["none"][1],TRAIN["process_test"],atol=1e-6)
    return blocks

def feature_names(config):
    role, added, dropped = config
    return [dropped, *added, *ROLES[role]]

def train_one(config, blocks, y, count, threads=1):
    keys = feature_names(config)
    fit, query = (np.column_stack([blocks[name][t] for name in keys]).astype(np.float32,copy=False)
                  for t in (0,1))
    params = extra_trees_params() | {"n_estimators":count,"n_jobs":threads}
    forest = ExtraTreesRegressor(**params).fit(fit,y)
    return forest.predict(query)

def evaluate(job):
    config, count = job
    result = dict(zip(("molecule","added","dropped"),config))
    result["trees"] = count
    for k,(blocks,y,truth) in enumerate(PARTS):
        prediction = train_one(config, blocks, y, count)
        assert prediction.shape == truth.shape and np.isfinite(prediction).all()
        result[f"r{k}"] = float(np.corrcoef(truth,prediction)[0,1])
        result[f"mae{k}"] = float(np.abs(truth-prediction).mean())
    for name in ("r","mae"):
        result[name] = np.mean([result[f"{name}{k}"] for k in range(3)])
    return result

def batch(configs,count,filename,workers=16):
    configs = sorted(set(configs))
    order = np.random.default_rng(419).permutation(len(configs))
    start = time.monotonic()
    table = []
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = [pool.submit(evaluate,(configs[q], count)) for q in order]
        for f in as_completed(jobs):
            table.append(f.result())
            if len(table)%10==0 or len(table)==len(jobs):
                pd.DataFrame(table).to_csv(OUT/(filename+".part"),index=False)
                print(filename,len(table),"/",len(jobs),"seconds",round(time.monotonic()-start,1),flush=True)
    ranked = pd.DataFrame(table).sort_values(["r","mae","molecule","added","dropped"],
                                             ascending=[False,True,True,True,True])
    ranked.to_csv(OUT/(filename+".part"),index=False)
    (OUT/(filename+".part")).replace(OUT/filename)
    return ranked

def broad():
    inner_partitions()
    configs = []
    for role in ("Morgan","Chemprop","Joint"):
        for width in range(len(STANDARD)+1):
            configs.extend((role,"".join(c),"none") for c in itertools.combinations(STANDARD,width))
    result = batch(configs,80,"screen.csv")
    print(result.groupby("molecule").head(2).to_string(index=False),flush=True)

if __name__ == "__main__":
    broad()
