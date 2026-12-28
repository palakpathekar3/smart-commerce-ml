
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_FILE = ROOT / "data/processed/clean_transactions.csv"
DATE_REFERENCE_FILE = ROOT / "data/features/forecasting_dataset.csv"
REPORT_DIR = ROOT / "reports"

FEATURES = [
    "StockCode",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "day_of_week",
    "month",
    "day_of_month",
    "is_weekend",
]

TARGET = "demand"

INITIAL_TRAIN_DAYS = 206
TEST_DAYS = 28
N_SPLITS = 5
TOP_N_PRODUCTS = 20


def create_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            n_jobs=2,
            random_state=42,
        ),
    }


def create_pipeline(model):
    numeric_features = [
        feature for feature in FEATURES
        if feature != "StockCode"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median"),
                numeric_features,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["StockCode"],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def build_fold_dataset(raw, train_end, test_end):
    # Product selection uses transactions available by train_end only.
    selection_data = raw[raw["Date"] <= train_end]

    top_products = (
        selection_data.groupby("StockCode")["Quantity"]
        .sum()
        .nlargest(TOP_N_PRODUCTS)
        .index
    )

    if len(top_products) != TOP_N_PRODUCTS:
        raise ValueError("Not enough products available for this fold.")

    # Include historical transactions needed for lag features.
    selected = raw[raw["StockCode"].isin(top_products)].copy()

    daily = (
        selected.groupby(["Date", "StockCode"])["Quantity"]
        .sum()
        .rename("demand")
    )

    all_dates = pd.date_range(
        raw["Date"].min(),
        test_end,
        freq="D",
    )

    complete_index = pd.MultiIndex.from_product(
        [all_dates, top_products],
        names=["Date", "StockCode"],
    )

    daily = (
        daily.reindex(complete_index, fill_value=0)
        .reset_index()
    )

    daily["demand"] = daily["demand"].astype("int64")
    daily = daily.sort_values(
        ["StockCode", "Date"]
    ).reset_index(drop=True)

    grouped = daily.groupby("StockCode")["demand"]

    for lag in [1, 7, 14, 28]:
        daily[f"lag_{lag}"] = grouped.shift(lag)

    daily["rolling_mean_7"] = (
        daily.groupby("StockCode")["demand"]
        .transform(lambda s: s.shift(1).rolling(7).mean())
    )

    daily["rolling_mean_28"] = (
        daily.groupby("StockCode")["demand"]
        .transform(lambda s: s.shift(1).rolling(28).mean())
    )

    daily["day_of_week"] = daily["Date"].dt.day_of_week
    daily["month"] = daily["Date"].dt.month
    daily["day_of_month"] = daily["Date"].dt.day
    daily["is_weekend"] = (
        daily["day_of_week"] >= 5
    ).astype(int)

    feature_columns = [
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28",
    ]

    daily = daily.dropna(subset=feature_columns).copy()

    train = daily[daily["Date"] <= train_end].copy()
    test = daily[
        (daily["Date"] > train_end)
        & (daily["Date"] <= test_end)
    ].copy()

    return train, test, top_products


def calculate_metrics(actual, predicted):
    error = predicted - actual
    total_actual = np.sum(actual)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "WAPE_pct": (
            np.sum(np.abs(error)) / total_actual * 100
            if total_actual > 0
            else np.nan
        ),
        "absolute_error_sum": np.sum(np.abs(error)),
        "actual_total": total_actual,
    }


def main():
    print("Loading raw transactions and reference dates...")

    raw = pd.read_csv(
        RAW_DATA_FILE,
        parse_dates=["InvoiceDate"],
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
        },
        low_memory=False,
    )

    raw["Date"] = raw["InvoiceDate"].dt.normalize()

    reference = pd.read_csv(
        DATE_REFERENCE_FILE,
        parse_dates=["Date"],
    )

    dates = np.array(sorted(reference["Date"].unique()))

    required_days = INITIAL_TRAIN_DAYS + N_SPLITS * TEST_DAYS

    if len(dates) < required_days:
        raise ValueError(
            f"Need at least {required_days} dates, found {len(dates)}."
        )

    print(f"Raw transactions: {len(raw):,}")
    print(f"Reference calendar dates: {len(dates)}")
    print(f"Initial training days: {INITIAL_TRAIN_DAYS}")
    print(f"Test days per fold: {TEST_DAYS}")
    print(f"Folds: {N_SPLITS}")
    print(f"Products selected per fold: {TOP_N_PRODUCTS}")

    fold_results = []
    prediction_results = []

    for fold in range(N_SPLITS):
        train_end_index = INITIAL_TRAIN_DAYS - 1 + fold * TEST_DAYS
        test_end_index = train_end_index + TEST_DAYS

        train_end = pd.Timestamp(dates[train_end_index])
        test_start = pd.Timestamp(dates[train_end_index + 1])
        test_end = pd.Timestamp(dates[test_end_index])

        train, test, top_products = build_fold_dataset(
            raw,
            train_end,
            test_end,
        )

        if test["Date"].nunique() != TEST_DAYS:
            raise ValueError(
                f"Fold {fold + 1} has an unexpected test date count."
            )

        print(f"\n{'=' * 65}")
        print(f"FOLD {fold + 1}")
        print(f"Training through: {train_end.date()}")
        print(f"Testing: {test_start.date()} to {test_end.date()}")
        print(f"Selected products: {len(top_products)}")
        print(f"Train rows: {len(train):,} | Test rows: {len(test):,}")

        X_train = train[FEATURES]
        y_train = train[TARGET]
        X_test = test[FEATURES]
        y_test = test[TARGET].to_numpy()

        for name, model in create_models().items():
            print(f"\nTraining {name}...")

            pipeline = create_pipeline(model)
            pipeline.fit(X_train, y_train)

            predicted = np.maximum(
                pipeline.predict(X_test),
                0,
            )

            metrics = calculate_metrics(y_test, predicted)

            fold_results.append({
                "fold": fold + 1,
                "model": name,
                "train_end": str(train_end.date()),
                "test_start": str(test_start.date()),
                "test_end": str(test_end.date()),
                "train_days": train["Date"].nunique(),
                "test_days": test["Date"].nunique(),
                "train_rows": len(train),
                "test_rows": len(test),
                "selected_products": len(top_products),
                **metrics,
            })

            prediction_frame = test[
                ["Date", "StockCode", "demand"]
            ].copy()

            prediction_frame["fold"] = fold + 1
            prediction_frame["model"] = name
            prediction_frame["predicted_demand"] = predicted

            prediction_results.append(prediction_frame)

            print(
                f"MAE: {metrics['MAE']:.2f} | "
                f"RMSE: {metrics['RMSE']:.2f} | "
                f"R2: {metrics['R2']:.4f} | "
                f"WAPE: {metrics['WAPE_pct']:.2f}%"
            )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    folds_df = pd.DataFrame(fold_results)
    predictions_df = pd.concat(
        prediction_results,
        ignore_index=True,
    )

    folds_df.to_csv(
        REPORT_DIR / "rolling_origin_backtest_folds.csv",
        index=False,
    )

    predictions_df.to_csv(
        REPORT_DIR / "rolling_origin_backtest_predictions.csv",
        index=False,
    )

    metric_columns = ["MAE", "RMSE", "R2", "WAPE_pct"]

    fold_summary = (
        folds_df.groupby("model")[metric_columns]
        .agg(["mean", "std"])
    )

    fold_summary.columns = [
        f"{metric}_fold_{stat}"
        for metric, stat in fold_summary.columns
    ]

    pooled_rows = []

    for name, group in predictions_df.groupby("model"):
        actual = group["demand"].to_numpy()
        predicted = group["predicted_demand"].to_numpy()

        pooled_rows.append({
            "model": name,
            "pooled_MAE": mean_absolute_error(actual, predicted),
            "pooled_RMSE": np.sqrt(
                mean_squared_error(actual, predicted)
            ),
            "pooled_R2": r2_score(actual, predicted),
            "pooled_WAPE_pct": (
                np.abs(predicted - actual).sum()
                / actual.sum() * 100
                if actual.sum() > 0
                else np.nan
            ),
            "fold_wins_by_MAE": int(
                (
                    folds_df.pivot(
                        index="fold",
                        columns="model",
                        values="MAE",
                    ).idxmin(axis=1) == name
                ).sum()
            ),
        })

    pooled_summary = pd.DataFrame(pooled_rows)

    summary = (
        fold_summary.reset_index()
        .merge(pooled_summary, on="model")
        .sort_values("pooled_MAE")
    )

    summary = summary.round(4)

    summary.to_csv(
        REPORT_DIR / "rolling_origin_backtest_summary.csv",
        index=False,
    )

    print("\nFINAL BACKTEST SUMMARY")
    print(summary.to_string(index=False))

    print("\nReports saved:")
    print(" - rolling_origin_backtest_folds.csv")
    print(" - rolling_origin_backtest_predictions.csv")
    print(" - rolling_origin_backtest_summary.csv")


if __name__ == "__main__":
    main()
