from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/processed/customer_transactions.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FEATURE_DIR = ROOT / "data/features"


def main():
    print("Loading customer transactions...")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["InvoiceDate"],
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
        },
        low_memory=False,
    )

    df["CustomerID"] = df["CustomerID"].astype("string")

    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    print("Building customer-level features...")

    customers = (
        df.groupby("CustomerID")
        .agg(
            recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
            frequency=("InvoiceNo", "nunique"),
            monetary=("Revenue", "sum"),
            product_diversity=("StockCode", "nunique"),
            total_quantity=("Quantity", "sum"),
        )
        .reset_index()
    )

    customers["average_order_value"] = (
        customers["monetary"] / customers["frequency"].clip(lower=1)
    )

    feature_columns = [
        "recency",
        "frequency",
        "monetary",
        "product_diversity",
        "total_quantity",
        "average_order_value",
    ]

    features = customers[feature_columns].copy()

    # These customer metrics should be non-negative.
    if (features < 0).any().any():
        raise ValueError("Negative customer features detected.")

    # Log transform skewed purchasing metrics.
    features["recency"] = np.log1p(features["recency"])

    for column in feature_columns[1:]:
        features[column] = np.log1p(features[column])

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    print("\nTesting K-Means cluster counts...")

    scores = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )

        labels = model.fit_predict(scaled_features)

        score = silhouette_score(
            scaled_features,
            labels,
            sample_size=min(3000, len(scaled_features)),
            random_state=42,
        )

        scores.append({
            "clusters": k,
            "silhouette_score": round(float(score), 4),
            "inertia": round(float(model.inertia_), 2),
        })

        print(f"K={k} | Silhouette={score:.4f}")

    best_k = max(scores, key=lambda item: item["silhouette_score"])["clusters"]

    print(f"\nSelected cluster count: {best_k}")

    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10,
    )

    customers["segment"] = final_model.fit_predict(scaled_features)

    # Save customer-level results.
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    customers.to_csv(
        FEATURE_DIR / "customer_segments.csv",
        index=False,
    )

    joblib.dump(
        {
            "scaler": scaler,
            "model": final_model,
            "feature_columns": feature_columns,
        },
        MODEL_DIR / "customer_segmentation.joblib",
    )

    profile = (
        customers.groupby("segment")[feature_columns]
        .mean()
        .round(2)
    )

    profile["customer_count"] = (
        customers.groupby("segment").size()
    )

    profile.to_csv(
        REPORT_DIR / "customer_segment_profiles.csv"
    )

    report = {
        "algorithm": "K-Means",
        "customer_count": int(len(customers)),
        "selected_clusters": int(best_k),
        "selection_method": "Highest silhouette score among K=2..6",
        "cluster_scores": scores,
        "segment_sizes": {
            str(int(key)): int(value)
            for key, value in customers["segment"].value_counts().items()
        },
        "feature_columns": feature_columns,
    }

    with open(
        REPORT_DIR / "customer_segmentation_evaluation.json",
        "w",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nCUSTOMER SEGMENT PROFILES")
    print("=" * 60)
    print(profile.to_string())

    print("\nCustomer segmentation completed.")
    print("Saved: data/features/customer_segments.csv")
    print("Saved: reports/customer_segment_profiles.csv")
    print("Saved: reports/customer_segmentation_evaluation.json")


if __name__ == "__main__":
    main()
