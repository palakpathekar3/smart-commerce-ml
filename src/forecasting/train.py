from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/features/forecasting_dataset.csv"
MODEL_DIR = ROOT / "models"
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


def main():
    print("Loading forecasting dataset...")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["Date"],
        dtype={"StockCode": "string"},
    )

    # Chronological split: first 80% of dates for training.
    unique_dates = sorted(df["Date"].unique())
    cutoff_index = int(len(unique_dates) * 0.8)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])

    train = df[df["Date"] < cutoff_date].copy()
    test = df[df["Date"] >= cutoff_date].copy()

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows: {len(test):,}")
    print(f"Cutoff date: {cutoff_date.date()}")

    numeric_features = [
        feature for feature in FEATURES
        if feature != "StockCode"
    ]

    categorical_features = ["StockCode"]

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
                categorical_features,
            ),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = []
    predictions = {}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        predicted = pipeline.predict(X_test)
        predicted = np.maximum(predicted, 0)

        mae = mean_absolute_error(y_test, predicted)
        rmse = np.sqrt(mean_squared_error(y_test, predicted))
        r2 = r2_score(y_test, predicted)

        results.append({
            "model": name,
            "MAE": round(float(mae), 4),
            "RMSE": round(float(rmse), 4),
            "R2": round(float(r2), 4),
        })

        predictions[name] = predicted

        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2: {r2:.4f}")

        import joblib

        model_filename = (
            name.lower().replace(" ", "_") + ".joblib"
        )

        joblib.dump(
            pipeline,
            MODEL_DIR / model_filename,
        )

    results_df = pd.DataFrame(results).sort_values(
        "MAE"
    )

    results_df.to_csv(
        REPORT_DIR / "forecasting_model_comparison.csv",
        index=False,
    )

    best_model = results_df.iloc[0]["model"]

    best_predictions = predictions[best_model]

    prediction_output = test[
        ["Date", "StockCode", "demand"]
    ].copy()

    prediction_output["predicted_demand"] = best_predictions

    prediction_output.to_csv(
        REPORT_DIR / "forecast_predictions.csv",
        index=False,
    )

    report = {
        "task": "One-day-ahead product demand prediction",
        "split": "Chronological 80/20 date split",
        "cutoff_date": str(cutoff_date.date()),
        "training_rows": int(len(train)),
        "testing_rows": int(len(test)),
        "best_model_by_mae": best_model,
        "results": results,
    }

    with open(
        REPORT_DIR / "forecasting_evaluation.json",
        "w",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nMODEL COMPARISON")
    print("=" * 55)
    print(results_df.to_string(index=False))

    print(f"\nBest model by MAE: {best_model}")
    print("Forecasting reports and models saved successfully.")


if __name__ == "__main__":
    main()
