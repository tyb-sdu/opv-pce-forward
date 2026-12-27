"""Fit a constant PCE offset on old-table forward predictions, then audit it."""
import csv
import json
import math
from pathlib import Path
from statistics import correlation, mean, median

RESULTS = Path(__file__).resolve().parent / "extensions"


def read(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def values(rows, col):
    return [float(row[col]) for row in rows]


def scores(actual, predicted):
    error = [p-y for y,p in zip(actual, predicted)]
    return {
        "n": len(error),
        "pearson_r": correlation(actual,predicted),
        "mae_pce_pp": mean(abs(e) for e in error),
        "rmse_pce_pp": math.sqrt(mean(e**2 for e in error)),
        "mean_bias_pce_pp": mean(error),
    }


def main():
    historical = read("predictions_historical_2024.csv")
    fit_y = values(historical, "PCE_max_percent")
    model_names = ("Base_CatBoost", "Base_XGBoost", "Cat_2D_device", "Blend_diverse")
    offsets = {}
    for name in model_names:
        pred = values(historical, name)
        offsets[name] = median(y-p for y,p in zip(fit_y, pred))
    fit = {"source": "historical_2024", "offset": "median of observed minus predicted PCE", "models": offsets}
    (RESULTS / "calibration_offsets.json").write_text(json.dumps(fit, indent=2) + "\n", encoding="utf-8")

    test = read("predictions_recent_repeat.csv")
    actual = values(test, "PCE_max_percent")
    predictions = [
        {k:row[k] for k in ("source_row","doi_group","Year","PCE_max_percent","material_exposure")}
        for row in test
    ]
    results = []
    for name, offset in offsets.items():
        raw = values(test, name)
        calibrated = [value + offset for value in raw]
        before, after = scores(actual, raw), scores(actual, calibrated)
        if not math.isclose(before["pearson_r"], after["pearson_r"], abs_tol=1e-12):
            raise RuntimeError("Adding a constant changed r")
        for row,value in zip(predictions, calibrated):
            row[name+"__calibrated"] = value
        results.append({"model":name,"offset_pce_pp":offset,"score":"before",**before})
        results.append({"model":name,"offset_pce_pp":offset,"score":"after",**after})
    for collection,name in [(results,"calibration_scores.csv"),(predictions,"predictions_recent_calibrated.csv")]:
        with (RESULTS / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(collection[0]))
            writer.writeheader()
            writer.writerows(collection)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
