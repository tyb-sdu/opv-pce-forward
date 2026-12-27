"""Each entry point fits one model from scratch and scores one test set."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

from .data import SEED, TEST_HASH, read_split


def run(case, predict, *, device_columns=(), chemprop=False):
    parser = argparse.ArgumentParser(description=f"OPV {case} | PCE stratified 80/20")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="原始表所在目录")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="输出根目录")
    if chemprop:
        parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    split, test_ids, actual = read_split(
        args.data_dir, device_columns, molecular=not device_columns,
    )
    print(f"{case} | split_setting={SEED} | train={len(split.train)} | test={len(split.test)}", flush=True)
    pred = predict(split, args.device) if chemprop else predict(split)
    pred = np.asarray(pred, dtype=float)
    if pred.shape != actual.shape or not np.isfinite(pred).all() or np.ptp(pred) == 0:
        raise ValueError("Invalid test predictions")
    r = float(pearsonr(actual, pred).statistic)
    mae = float(mean_absolute_error(actual, pred))
    dest = args.output_dir / case
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "sample_id": test_ids,
        "experimental_pce": actual,
        "predicted_pce": pred,
    }).to_csv(dest / "predictions.csv", index=False)
    report = {
        "case": case, "split_setting": SEED, "train": len(split.train), "test": len(split.test),
        "test_id_check": TEST_HASH, "pearson_r": round(r, 2), "mae_pce_pp": round(mae, 2),
    }
    if chemprop:
        report["device"] = args.device
    (dest / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{case} | Pearson r = {r:.2f} | MAE = {mae:.2f} pp | {dest}")
