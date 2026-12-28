import numpy as np
import pandas as pd

from src.forecasting.croston_baseline import rolling_croston


def main():
    data = pd.read_csv(
        "data/features/forecasting_dataset.csv",
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    final_test_start = pd.Timestamp("2011-10-01")
    training_data = data[data["Date"] < final_test_start]

    dates = sorted(training_data["Date"].unique())
    split = int(len(dates) * 0.8)
    validation_start = pd.Timestamp(dates[split])

    print("Validation starts:", validation_start.date())

    results = []

    for alpha in [0.05, 0.1, 0.2, 0.3]:
        all_actual = []
        all_predicted = []

        for stock_code, product in training_data.groupby("StockCode"):
            product = product.sort_values("Date")

            early_train = product[
                product["Date"] < validation_start
            ]
            validation = product[
                product["Date"] >= validation_start
            ]

            if early_train.empty or validation.empty:
                continue

            actual = validation["demand"].to_numpy()

            predicted = rolling_croston(
                early_train["demand"].to_numpy(),
                actual,
                alpha=alpha,
            )

            all_actual.extend(actual)
            all_predicted.extend(predicted)

        actual = np.asarray(all_actual)
        predicted = np.asarray(all_predicted)
        errors = predicted - actual

        results.append({
            "alpha": alpha,
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(errors ** 2)),
            "WAPE_pct": (
                np.sum(np.abs(errors)) / np.sum(actual) * 100
            ),
            "observations": len(actual),
        })

    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv(
        "reports/croston_alpha_validation.csv",
        index=False,
    )

    print("\nAlpha validation results:")
    print(results_df.to_string(index=False))

    best = results_df.iloc[0]
    print(f"\nSelected alpha: {best['alpha']}")
    print("Selection metric: Validation MAE")


if __name__ == "__main__":
    main()
