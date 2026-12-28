import numpy as np
import pandas as pd
import pytest

from src.forecasting.rolling_origin_backtest import (
    build_fold_dataset,
    calculate_metrics,
)


def make_synthetic_transactions():
    dates = pd.date_range("2011-01-01", periods=38, freq="D")
    rows = []

    # Twenty products with training history.
    for product_number in range(20):
        product = f"P{product_number:02d}"

        for day_index, date in enumerate(dates[:35]):
            # Create one zero-demand day for P00.
            if product == "P00" and day_index == 33:
                continue

            rows.append({
                "Date": date,
                "StockCode": product,
                "Quantity": 1,
            })

    # A product appearing only after the training cutoff.
    for date in dates[35:]:
        rows.append({
            "Date": date,
            "StockCode": "FUTURE_ONLY",
            "Quantity": 1000,
        })

    # Add test-period demand for P00.
    rows.append({
        "Date": dates[35],
        "StockCode": "P00",
        "Quantity": 7,
    })

    return pd.DataFrame(rows), dates


def test_product_selection_uses_training_data_only():
    raw, dates = make_synthetic_transactions()

    train, test, products = build_fold_dataset(
        raw,
        train_end=dates[34],
        test_end=dates[37],
    )

    assert len(products) == 20
    assert "FUTURE_ONLY" not in products
    assert train["Date"].max() == dates[34]
    assert test["Date"].min() == dates[35]
    assert test["Date"].max() == dates[37]


def test_zero_demand_calendar_days_are_preserved():
    raw, dates = make_synthetic_transactions()

    train, _, _ = build_fold_dataset(
        raw,
        train_end=dates[34],
        test_end=dates[37],
    )

    zero_demand = train[
        (train["StockCode"] == "P00")
        & (train["Date"] == dates[33])
    ]

    assert len(zero_demand) == 1
    assert zero_demand.iloc[0]["demand"] == 0


def test_test_day_lag_uses_previous_actual_demand():
    raw, dates = make_synthetic_transactions()

    _, test, _ = build_fold_dataset(
        raw,
        train_end=dates[34],
        test_end=dates[37],
    )

    row = test[
        (test["StockCode"] == "P00")
        & (test["Date"] == dates[35])
    ].iloc[0]

    # Day 36 has demand 7, but lag_1 must contain day 35's demand.
    assert row["demand"] == 7
    assert row["lag_1"] == 1


def test_pooled_metrics_are_calculated_correctly():
    actual = np.array([1, 2, 3])
    predicted = np.array([2, 2, 4])

    metrics = calculate_metrics(actual, predicted)

    assert metrics["MAE"] == pytest.approx(2 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["WAPE_pct"] == pytest.approx(100 / 3)
    assert metrics["absolute_error_sum"] == pytest.approx(2)
    assert metrics["actual_total"] == pytest.approx(6)
