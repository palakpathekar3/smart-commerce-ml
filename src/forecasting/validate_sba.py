import numpy as np
import pandas as pd

from src.forecasting.croston_baseline import (
    rolling_croston,
    rolling_sba_croston,
)


def main():
    data = pd.read_csv(
        "data/features/forecasting_dataset.csv",
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    training = data[data["Date"] < "2011-10-01"]
    dates = sorted(training["Date"].unique())
    validation_start = pd.Timestamp(dates[int(len(dates) * 0.8)])

    results = []

    for alpha in [0.05, 0.1, 0.2, 0.3]:
        actual_all = []
        croston_all = []
        sba_all = []

        for stock_code, product in training.groupby("StockCode"):
            product = product.sort_values("Date")

            early = product[product["Date"] < validation_start]
            validation = product[product["Date"] >= validation_start]

            actual = validation["demand"].to_numpy(dtype=float)
            initial = early["demand"].to_numpy(dtype=float)

            croston = rolling_croston(initial, actual, alpha)
            sba = rolling_sba_croston(initial, actual, alpha)

            actual_all.extend(actual)
            croston_all.extend(croston)
            sba_all.extend(sba)

        actual = np.asarray(actual_all)
        croston = np.asarray(croston_all)
        sba = np.asarray(sba_all)

        results.append({
            "alpha": alpha,
            "Croston_MAE": np.mean(np.abs(actual - croston)),
            "SBA_MAE": np.mean(np.abs(actual - sba)),
            "Croston_RMSE": np.sqrt(np.mean((actual - croston) ** 2)),
            "SBA_RMSE": np.sqrt(np.mean((actual - sba) ** 2)),
        })

    result = pd.DataFrame(results)
    result.to_csv("reports/croston_sba_validation.csv", index=False)

    print(result.round(3).to_string(index=False))

    best = result.loc[result["SBA_MAE"].idxmin()]
    print("\nBest SBA alpha:", best["alpha"])
    print("Best SBA validation MAE:", round(best["SBA_MAE"], 3))


if __name__ == "__main__":
    main()
