"""Read the two original workbooks and reproduce the ordered seed-42 partition."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
LABEL = "PCE_max_percent"
WORKBOOKS = (
    ("OPV_database_b02_renormalized.xlsx",
     "97d88653ebe3a13f86ab968175de77ede7c2b960f94e77c36e843ea81210e138"),
    ("2025.1-2026.7终.xlsx",
     "bf9f3aea1fbd9a4156f93a9f77e729cece3a62ddb86da34efa5ecf4b5dfc8f0b"),
)
# Verify the ordered sample IDs without shipping a split file.
TRAIN_HASH = "3c139d72ecb92cf9e96530f6a70590e028e5fa84756d2d48630afb10ab595ea9"
TEST_HASH = "90602d238bca934e1e5747d53ee1673ff68e718cb9dbcf6da290121d8ef806d1"
SMILES = ["Donor_smiles", "Acceptor_smiles"]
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


@dataclass
class Split:
    rows: pd.DataFrame
    train: np.ndarray
    test: np.ndarray
    y_train: np.ndarray


def read_split(folder, extra_columns=(), *, molecular=True):
    columns = ["DOI", LABEL, *PROCESS_NUMERIC, *CATEGORICAL, "Spin_coating_rate_rpm",
               *POLYMER, *extra_columns]
    if molecular:
        columns += SMILES
    sheets = []
    for name, expected in WORKBOOKS:
        path = folder / name
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"文件校验失败，请核对原始表版本及行顺序：{name}")
            stream.seek(0)
            sheets.append(pd.read_excel(stream, engine="openpyxl", usecols=columns,
                                        keep_default_na=False))
    rows = pd.concat(sheets, ignore_index=True)
    rows["sample_id"] = np.arange(1, len(rows) + 1)
    rows[LABEL] = pd.to_numeric(rows[LABEL], errors="coerce")
    rows = rows.loc[np.isfinite(rows[LABEL])].reset_index(drop=True)
    if len(rows) != 7302 or not rows[LABEL].between(0, 100).all():
        raise ValueError("Unexpected number or range of PCE labels")

    # The original stratification operated on a concatenation of two DOI blocks.
    # Restore that order only. Both blocks are pooled before the actual split.
    doi = (rows.DOI.astype(str).str.strip().str.lower()
           .str.replace(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", regex=True)
           .str.rstrip(".,;"))
    blocks = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    order = np.concatenate(next(blocks.split(rows, groups=doi)))
    rows = rows.iloc[order].reset_index(drop=True)
    bins = pd.cut(rows[LABEL], [*range(0, 20, 2), np.inf], right=False).cat.codes
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = map(np.sort, next(splitter.split(rows, bins)))
    for indices, count, digest in ((train, 5841, TRAIN_HASH), (test, 1461, TEST_HASH)):
        ids = rows.sample_id.to_numpy(dtype="<i8")[indices]
        if len(ids) != count or sha256(ids.tobytes()).hexdigest() != digest:
            raise ValueError("样本编号或顺序与原实验不一致，请检查依赖版本")
    # No target, identifier or DOI is available to the feature builders.
    y = rows.pop(LABEL).to_numpy(dtype=float)
    ids = rows.pop("sample_id").to_numpy()
    features = rows.drop(columns="DOI")
    return Split(features, train, test, y[train]), ids[test], y[test]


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


def context(frame):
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
    flags = frame[POLYMER].apply(pd.to_numeric, errors="coerce")
    return pd.concat([process, flags], axis=1)


def encode(frame, split, categories=CATEGORICAL):
    numeric = [col for col in frame if col not in categories]
    prep = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
        ), numeric),
        ("categorical", OneHotEncoder(
            min_frequency=3, handle_unknown="ignore", sparse_output=False,
        ), list(categories)),
    ])
    return prep.fit_transform(frame.iloc[split.train]), prep.transform(frame.iloc[split.test])
