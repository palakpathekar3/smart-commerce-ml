from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/features/forecasting_dataset.csv"
PREDICTION_FILE = ROOT / "reports/forecast_predictions.csv"

ROW_OUTPUT = ROOT / "reports/forecasting_error_analysis.csv"
PRODUCT_OUTPUT = ROOT / "reports/forecasting_product_error_summary.csv"


def main():
    print("Loading actual demand and model predictions...")

    actual = pd.read_csv(
        DATA_FILE,
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    predictions = pd.read_csv(
        PREDICTION_FILE,
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    # Match each prediction with its actual product and date.
    results = actual[
        ["Date", "StockCode", "demand"]
    ].merge(
        predictions[
            ["Date", "StockCode", "predicted_demand"]
        ],
        on=["Date", "StockCode"],
        how="inner",
        validate="one_to_one",
    )

    if results.empty:
        raise ValueError("No matching actual values and predictions found.")

    results = results.rename(
        columns={"demand": "actual_demand"}
    )

    # Positive error means overprediction.
    results["error"] = (
        results["predicted_demand"] - results["actual_demand"]
    )

    results["absolute_error"] = results["error"].abs()

    results["absolute_percentage_error_pct"] = np.where(
        results["actual_demand"] > 0,
        results["absolute_error"] / results["actual_demand"] * 100,
        np.nan,
    )

    results.to_csv(ROW_OUTPUT, index=False)

    # Product-level error metrics.
    summary = results.groupby("StockCode").agg(
        observations=("actual_demand", "count"),
        actual_total=("actual_demand", "sum"),
        predicted_total=("predicted_demand", "sum"),
        MAE=("absolute_error", "mean"),
        RMSE=("error", lambda x: np.sqrt(np.mean(x ** 2))),
        mean_bias=("error", "mean"),
        total_absolute_error=("absolute_error", "sum"),
    ).reset_index()

    summary["WAPE_pct"] = np.where(
        summary["actual_total"] > 0,
        summary["total_absolute_error"]
        / summary["actual_total"] * 100,
        np.nan,
    )

    summary = summary.drop(
        columns=["total_absolute_error"]
    ).sort_values("WAPE_pct", ascending=False)

    summary.to_csv(PRODUCT_OUTPUT, index=False)

    print(f"\nMatched predictions: {len(results):,}")
    print(f"Products analyzed: {len(summary):,}")

    print("\nTOP 10 PRODUCTS BY WAPE")
    print("=" * 65)
    print(summary.head(10).to_string(index=False))

    print("\nReports saved:")
    print(ROW_OUTPUT)
    print(PRODUCT_OUTPUT)


if __name__ == "__main__":
    main()
