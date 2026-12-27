"""Recalculate metrics from predictions with the Python standard library."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import struct

# Hash of the ordered test pairs (sample ID, measured PCE). No raw data needed.
TRUTH = "10df6408246db31ffe20f68462d8fd3d7f89b759bb7ef553c52faebcd910ffa4"
REFERENCE = {
    "S003": (0.88, 1.79),
    "S005": (0.89, 1.69),
    "S006": (0.87, 1.86),
    "S007": (0.85, 2.01),
    "S016": (0.82, 2.23),
    "S019": (0.90, 1.62),
    "S038": (0.88, 1.58),
    "S053": (0.92, 1.38),
}


def check(folder, case):
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    digest = sha256()
    actual, predicted = [], []
    for row in rows:
        y = float(row["experimental_pce"])
        digest.update(struct.pack("<qd", int(row["sample_id"]), y))
        actual.append(y)
        predicted.append(float(row["predicted_pce"]))
    if len(rows) != 1461 or digest.hexdigest() != TRUTH:
        raise ValueError("测试样本编号、顺序或实测 PCE 有变化")
    if not all(map(math.isfinite, predicted)):
        raise ValueError("预测含空值或无穷值")
    r = statistics.correlation(actual, predicted)
    mae = statistics.fmean(abs(x - y) for x, y in zip(actual, predicted))
    print(f"{case} | n={len(rows)} | Pearson r = {r:.2f} | MAE = {mae:.2f} pp")
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if (report["case"], report["seed"], report["train"], report["test"]) != (case, 42, 5841, 1461):
        raise ValueError("实验标识或划分信息不一致")
    scores = round(r, 2), round(mae, 2)
    if scores != (report["pearson_r"], report["mae_pce_pp"]):
        raise ValueError("metrics.json 与逐条预测复算结果不一致")
    if scores != REFERENCE[case]:
        ref_r, ref_mae = REFERENCE[case]
        raise ValueError(f"结果与参考值 r = {ref_r:.2f}, MAE = {ref_mae:.2f} 有差异")


def main():
    parser = argparse.ArgumentParser(description="复核单个模型或全部八个模型的测试结果")
    parser.add_argument("case", type=str.upper, choices=[*REFERENCE, "ALL"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    failures = []
    for case in REFERENCE if args.case == "ALL" else [args.case]:
        try:
            check(args.output_dir / case, case)
        except (OSError, ValueError, KeyError, struct.error) as error:
            failures.append(f"{case} | {error}")
    if failures:
        raise SystemExit("\n".join(failures))
    print("验证通过")


if __name__ == "__main__":
    main()
