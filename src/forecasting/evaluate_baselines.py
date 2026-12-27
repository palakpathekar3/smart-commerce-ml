from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/features/forecasting_dataset.csv"
PREDICTION_FILE = ROOT / "reports/forecast_predictions.csv"
REPORT_FILE = ROOT / "reports/forecasting_evaluation.json"
OUTPUT_FILE = ROOT / "reports/forecasting_baseline_comparison.csv"


def calculate_metrics(name, actual, predicted):
    predicted = np.maximum(np.asarray(predicted), 0)

    return {
        "model": name,
        "MAE": round(float(mean_absolute_error(actual, predicted)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
        "R2": round(float(r2_score(actual, predicted)), 4),
    }


def main():
    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    predictions = pd.read_csv(
        PREDICTION_FILE,
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    test = df[df["Date"].isin(predictions["Date"].unique())].copy()

    # Match predictions to their corresponding product and date.
    test = test.merge(
        predictions[["Date", "StockCode", "predicted_demand"]],
        on=["Date", "StockCode"],
        how="inner",
        validate="one_to_one",
    )

    actual = test["demand"]

    results = [
        calculate_metrics(
            "Lag-1 Baseline",
            actual,
            test["lag_1"],
        ),
        calculate_metrics(
            "Lag-7 Baseline",
            actual,
            test["lag_7"],
        ),
        calculate_metrics(
            "Random Forest",
            actual,
            test["predicted_demand"],
        ),
    ]

    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv(OUTPUT_FILE, index=False)

    report = json.loads(REPORT_FILE.read_text())
    report["baseline_comparison"] = results

    best_baseline_mae = min(
        item["MAE"]
        for item in results
        if item["model"] != "Random Forest"
    )

    rf_mae = next(
        item["MAE"]
        for item in results
        if item["model"] == "Random Forest"
    )

    report["random_forest_beats_best_baseline"] = (
        rf_mae < best_baseline_mae
    )

    REPORT_FILE.write_text(json.dumps(report, indent=4))

    print("\nBASELINE VS MACHINE LEARNING")
    print("=" * 55)
    print(results_df.to_string(index=False))

    if rf_mae < best_baseline_mae:
        print("\nRandom Forest beats the best simple baseline.")
    else:
        print("\nRandom Forest does NOT beat the best simple baseline.")
        print("Further feature engineering is needed.")

    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"Updated: {REPORT_FILE}")


if __name__ == "__main__":
    main()
