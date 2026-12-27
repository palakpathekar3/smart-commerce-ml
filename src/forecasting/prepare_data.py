from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/clean_transactions.csv"
OUTPUT_DIR = ROOT / "data/features"


def main():
    print("Loading cleaned transactions...")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["InvoiceDate"],
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
        },
        low_memory=False,
    )

    df["Date"] = df["InvoiceDate"].dt.normalize()

    # Use the same chronological cutoff as recommendation evaluation.
    unique_dates = sorted(df["Date"].unique())
    cutoff_index = int(len(unique_dates) * 0.8)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])

    train = df[df["Date"] < cutoff_date].copy()

    # Select products using training data only.
    top_products = (
        train.groupby("StockCode")["Quantity"]
        .sum()
        .nlargest(20)
        .index
    )

    selected = df[df["StockCode"].isin(top_products)].copy()

    # Aggregate sales per product per calendar day.
    daily = (
        selected.groupby(["Date", "StockCode"])["Quantity"]
        .sum()
        .reset_index(name="demand")
    )

    # Create complete product-date combinations.
    all_dates = pd.date_range(
        df["Date"].min(),
        df["Date"].max(),
        freq="D",
    )

    complete_index = pd.MultiIndex.from_product(
        [all_dates, top_products],
        names=["Date", "StockCode"],
    )

    daily = (
        daily.set_index(["Date", "StockCode"])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )

    daily["demand"] = daily["demand"].astype("int64")

    # Sort before calculating lag features.
    daily = daily.sort_values(
        ["StockCode", "Date"]
    ).reset_index(drop=True)

    grouped = daily.groupby("StockCode")["demand"]

    # Historical demand features.
    for lag in [1, 7, 14, 28]:
        daily[f"lag_{lag}"] = grouped.shift(lag)

    # Rolling features use past values only.
    daily["rolling_mean_7"] = (
        daily.groupby("StockCode")["demand"]
        .transform(
            lambda series: series.shift(1).rolling(7).mean()
        )
    )

    daily["rolling_mean_28"] = (
        daily.groupby("StockCode")["demand"]
        .transform(
            lambda series: series.shift(1).rolling(28).mean()
        )
    )

    # Calendar features.
    daily["day_of_week"] = daily["Date"].dt.dayofweek
    daily["month"] = daily["Date"].dt.month
    daily["day_of_month"] = daily["Date"].dt.day
    daily["is_weekend"] = (
        daily["day_of_week"] >= 5
    ).astype(int)

    # Remove rows without sufficient historical data.
    feature_columns = [
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28",
    ]

    daily = daily.dropna(subset=feature_columns).copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "forecasting_dataset.csv"
    daily.to_csv(output_file, index=False)

    print("\nFORECASTING DATASET")
    print("=" * 50)
    print(f"Selected products: {len(top_products)}")
    print(f"Cutoff date: {cutoff_date.date()}")
    print(f"Rows: {len(daily):,}")
    print(f"Date range: {daily['Date'].min()} to {daily['Date'].max()}")
    print(f"Zero-demand observations: {(daily['demand'] == 0).sum():,}")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()
