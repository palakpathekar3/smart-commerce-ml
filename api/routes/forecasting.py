from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/forecast", tags=["Forecasting"])

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/processed/clean_transactions.csv"
FORECAST_DATA_FILE = ROOT / "data/features/forecasting_dataset.csv"
MODEL_FILE = ROOT / "models/random_forest.joblib"
METADATA_FILE = ROOT / "data/features/product_embedding_metadata.csv"


@lru_cache(maxsize=1)
def load_forecasting_resources():
    print("Loading demand forecasting resources...")

    model = joblib.load(MODEL_FILE)

    # The forecasting dataset defines the 20 supported products.
    forecast_data = pd.read_csv(
        FORECAST_DATA_FILE,
        dtype={"StockCode": "string"},
        parse_dates=["Date"],
    )

    supported_products = set(
        forecast_data["StockCode"].dropna().astype(str)
    )

    # Load historical transactions.
    transactions = pd.read_csv(
        DATA_FILE,
        parse_dates=["InvoiceDate"],
        dtype={"StockCode": "string"},
        low_memory=False,
    )

    transactions["Date"] = transactions["InvoiceDate"].dt.normalize()

    transactions = transactions[
        transactions["StockCode"].isin(supported_products)
    ]

    daily = (
        transactions.groupby(["Date", "StockCode"])["Quantity"]
        .sum()
        .reset_index(name="demand")
    )

    # Restore missing product/date combinations as zero demand.
    all_dates = pd.date_range(
        transactions["Date"].min(),
        transactions["Date"].max(),
        freq="D",
    )

    complete_index = pd.MultiIndex.from_product(
        [all_dates, sorted(supported_products)],
        names=["Date", "StockCode"],
    )

    daily = (
        daily.set_index(["Date", "StockCode"])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )

    metadata = pd.read_csv(
        METADATA_FILE,
        dtype={"StockCode": "string"},
    )

    product_lookup = (
        metadata.drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
        .to_dict()
    )

    print("Forecasting resources loaded.")

    return model, daily, supported_products, product_lookup


@router.get("/{stock_code}")
def forecast_product_demand(stock_code: str):
    model, daily, supported_products, product_lookup = (
        load_forecasting_resources()
    )

    stock_code = stock_code.strip()

    if stock_code not in supported_products:
        raise HTTPException(
            status_code=404,
            detail="Product not supported by the forecasting model.",
        )

    history = (
        daily[daily["StockCode"] == stock_code]
        .sort_values("Date")["demand"]
        .to_numpy(dtype=float)
    )

    if len(history) < 28:
        raise HTTPException(
            status_code=422,
            detail="Insufficient historical demand for forecasting.",
        )

    forecast_date = daily["Date"].max() + pd.Timedelta(days=1)

    features = pd.DataFrame([{
        "StockCode": stock_code,
        "lag_1": history[-1],
        "lag_7": history[-7],
        "lag_14": history[-14],
        "lag_28": history[-28],
        "rolling_mean_7": np.mean(history[-7:]),
        "rolling_mean_28": np.mean(history[-28:]),
        "day_of_week": forecast_date.day_of_week,
        "month": forecast_date.month,
        "day_of_month": forecast_date.day,
        "is_weekend": int(forecast_date.day_of_week >= 5),
    }])

    prediction = float(model.predict(features)[0])
    prediction = max(0.0, prediction)

    return {
        "stock_code": stock_code,
        "description": product_lookup.get(stock_code),
        "forecast_date": forecast_date.date().isoformat(),
        "predicted_demand": round(prediction, 2),
        "estimated_units": round(prediction),
        "forecast_type": "One-day-ahead demand prediction",
        "model": "Random Forest",
    }
