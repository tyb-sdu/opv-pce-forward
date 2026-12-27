"""S038 | Process, polymer flags and device information without molecular vectors."""
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from opv.cli import run
from opv.data import EXPLICIT_NONE, MISSING, NA, SEED, context, encode

# Preserve the original block order, including spaces in the two Excel headers.
BLOCKS = [
    ["Device_structure_type"],
    ["ETL_material", "HTL_material"],
    ["ETL_thickness_nm", "HTL_thickness_nm", "ETL_concentration _mg_ml", "HTL_concentration _mg_ml"],
    ["Device_area_cm2"],
    ["Donor_concentration_mg_ml", "Acceptor_concentration_mg_ml"],
    ["Solvent_vapor_annealing", "Solvent_vapor_annealing_time_s", "Vac_annealing_time_h"],
]
TEXT = {"Device_structure_type", "ETL_material", "HTL_material", "Solvent_vapor_annealing"}


def category(value):
    if pd.isna(value):
        return MISSING
    text = " ".join(str(value).casefold().split())
    if text in NA:
        return MISSING
    if text in EXPLICIT_NONE:
        return "__explicit_none__"
    text = re.sub(r"\s*([:/])\s*", r"\1", text)
    return "pedot:pss" if text in {"pedot pss", "pedot-pss", "pedot/pss"} else text


def predict(split):
    blocks = [encode(context(split.rows), split)]
    for columns in BLOCKS:
        frame = split.rows[columns].copy()
        categories = [c for c in columns if c in TEXT]
        for col in columns:
            if col in TEXT:
                frame[col] = frame[col].map(category).astype(object)
            else:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        blocks.append(encode(frame, split, categories))
    train, test = [np.column_stack(parts).astype(np.float32) for parts in zip(*blocks)]
    trees = ExtraTreesRegressor(
        n_estimators=240, max_features=0.075, min_samples_leaf=1,
        max_depth=None, n_jobs=8, random_state=SEED,
    )
    return trees.fit(train, split.y_train).predict(test)


if __name__ == "__main__":
    run("S038", predict, device_columns=[c for group in BLOCKS for c in group])
