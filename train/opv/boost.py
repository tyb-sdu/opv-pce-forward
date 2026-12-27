"""Regression settings shared by the fingerprint and graph experiments."""
from .data import SEED


def lightgbm(threads):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        objective="regression", n_estimators=260, learning_rate=0.025,
        num_leaves=42, max_depth=6, min_child_samples=25, reg_lambda=6.0, reg_alpha=0.35,
        subsample=1.0, subsample_freq=1, colsample_bytree=0.25, max_bin=63,
        force_col_wise=True, deterministic=True, random_state=SEED,
        verbosity=-1, n_jobs=threads,
    )


def catboost():
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        depth=7, learning_rate=0.045, l2_leaf_reg=6, rsm=0.3, random_strength=1.5,
        iterations=200, loss_function="RMSE", random_seed=SEED, thread_count=2,
        verbose=False, allow_writing_files=False,
    )
