import numpy as np
import pandas as pd


def initialize_croston(demand, alpha=0.1):
    demand = np.asarray(demand, dtype=float)
    nonzero = np.flatnonzero(demand > 0)

    if len(nonzero) == 0:
        return None, None, len(demand) + 1

    first = nonzero[0]
    size = demand[first]
    interval = first + 1
    previous = first

    for index in nonzero[1:]:
        gap = index - previous
        size = alpha * demand[index] + (1 - alpha) * size
        interval = alpha * gap + (1 - alpha) * interval
        previous = index

    elapsed = len(demand) - previous
    return size, interval, elapsed


def rolling_croston(train, actual, alpha=0.1):
    size, interval, elapsed = initialize_croston(train, alpha)
    forecasts = []

    for value in actual:
        forecast = (
            size / interval
            if size is not None and interval is not None
            else 0.0
        )
        forecasts.append(forecast)

        # Update only after the day's actual demand is observed.
        if value > 0:
            if size is None:
                size = value
                interval = elapsed
            else:
                size = alpha * value + (1 - alpha) * size
                interval = alpha * elapsed + (1 - alpha) * interval

            elapsed = 1
        else:
            elapsed += 1

    return np.asarray(forecasts)



def rolling_sba_croston(train, actual, alpha=0.1):
    """Rolling Croston forecast with SBA bias correction."""
    forecasts = []
    size, interval, elapsed = initialize_croston(train, alpha)

    for value in actual:
        if size is None or interval is None:
            forecast = 0.0
        else:
            forecast = (1 - alpha / 2) * (size / interval)

        forecasts.append(forecast)

        if value > 0:
            if size is None:
                size = value
                interval = elapsed
            else:
                size = alpha * value + (1 - alpha) * size
                interval = alpha * elapsed + (1 - alpha) * interval

            elapsed = 1
        else:
            elapsed += 1

    return np.asarray(forecasts)


def metrics(actual, predicted):
    error = predicted - actual
    return {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error**2)),
        "WAPE_pct": (
            np.sum(np.abs(error)) / np.sum(actual) * 100
            if np.sum(actual) > 0 else np.nan
        ),
    }


def main():
    data = pd.read_csv(
        "data/features/forecasting_dataset.csv",
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    predictions = pd.read_csv(
        "reports/forecast_predictions.csv",
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    results = []
    all_actual = []
    all_croston = []
    all_sba = []
    all_rf = []

    for stock_code, test in predictions.groupby("StockCode"):
        test = test.sort_values("Date")
        product = data[data["StockCode"] == stock_code].sort_values("Date")
        train = product[product["Date"] < test["Date"].min()]

        actual = test["demand"].to_numpy(dtype=float)
        rf_pred = test["predicted_demand"].to_numpy(dtype=float)

        croston_pred = rolling_croston(
            train["demand"].to_numpy(dtype=float),
            actual,
        )

        sba_pred = rolling_sba_croston(
            train["demand"].to_numpy(dtype=float),
            actual,
            alpha=0.2,
        )

        c = metrics(actual, croston_pred)
        s = metrics(actual, sba_pred)
        r = metrics(actual, rf_pred)

        results.append({
            "StockCode": stock_code,
            "zero_demand_pct": (actual == 0).mean() * 100,
            "Croston_MAE": c["MAE"],
            "SBA_MAE": s["MAE"],
            "RF_MAE": r["MAE"],
            "Croston_RMSE": c["RMSE"],
            "SBA_RMSE": s["RMSE"],
            "RF_RMSE": r["RMSE"],
            "Croston_WAPE": c["WAPE_pct"],
            "SBA_WAPE": s["WAPE_pct"],
            "RF_WAPE": r["WAPE_pct"],
            "MAE_winner": min(
                [("Croston", c["MAE"]),
                 ("SBA", s["MAE"]),
                 ("Random Forest", r["MAE"])],
                key=lambda item: item[1],
            )[0],
        })

        all_actual.extend(actual)
        all_croston.extend(croston_pred)
        all_sba.extend(sba_pred)
        all_rf.extend(rf_pred)

    result = pd.DataFrame(results).sort_values("StockCode")

    print("\nROLLING CROSTON, SBA, AND RANDOM FOREST")
    print(result.round(2).to_string(index=False))

    print("\nPRODUCT-LEVEL MAE WINNERS")
    print(result["MAE_winner"].value_counts().to_string())

    actual = np.asarray(all_actual)
    croston = np.asarray(all_croston)
    sba = np.asarray(all_sba)
    rf = np.asarray(all_rf)

    print("\nOVERALL METRICS — ALL 1,400 OBSERVATIONS")
    print("Rolling Croston (alpha=0.1):", metrics(actual, croston))
    print("SBA Croston (alpha=0.2):", metrics(actual, sba))
    print("Random Forest:", metrics(actual, rf))

    result.to_csv(
        "reports/rolling_croston_comparison.csv",
        index=False,
    )
    print("\nSaved: reports/rolling_croston_comparison.csv")


if __name__ == "__main__":
    main()
