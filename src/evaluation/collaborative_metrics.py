from pathlib import Path
import json

import pandas as pd

from src.recommendation.collaborative import (
    build_item_similarity,
    recommend_for_customer,
)
from src.evaluation.recommendation_metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/customer_transactions.csv"
REPORT_DIR = ROOT / "reports"


def main():
    print("Loading customer transactions...")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["InvoiceDate"],
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "CustomerID": "Int64",
        },
        low_memory=False,
    )

    df["Date"] = df["InvoiceDate"].dt.normalize()

    unique_dates = sorted(df["Date"].dropna().unique())
    cutoff_index = int(len(unique_dates) * 0.8)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])

    train = df[df["Date"] < cutoff_date].copy()
    test = df[df["Date"] >= cutoff_date].copy()

    print(f"Training transactions: {len(train):,}")
    print(f"Test transactions: {len(test):,}")
    print(f"Cutoff date: {cutoff_date.date()}")

    print("\nBuilding item similarity...")
    similarity, customers, products = build_item_similarity(train)

    train_items = (
        train.groupby("CustomerID")["StockCode"]
        .apply(set)
        .to_dict()
    )

    test_items = (
        test.groupby("CustomerID")["StockCode"]
        .apply(set)
        .to_dict()
    )

    known_products = set(products)

    results = {
        5: {"precision": [], "recall": [], "ndcg": []},
        10: {"precision": [], "recall": [], "ndcg": []},
        20: {"precision": [], "recall": [], "ndcg": []},
    }

    evaluated_customers = 0
    customers_without_recommendations = 0

    for customer_id, future_items in test_items.items():
        seen = train_items.get(customer_id, set())

        if not seen:
            continue

        relevant = (future_items & known_products) - seen

        if not relevant:
            continue

        recommendations = recommend_for_customer(
            customer_id,
            train_items,
            similarity,
            products,
            top_k=20,
        )

        if not recommendations:
            customers_without_recommendations += 1
            continue

        evaluated_customers += 1

        for k in results:
            results[k]["precision"].append(
                precision_at_k(recommendations, relevant, k)
            )
            results[k]["recall"].append(
                recall_at_k(recommendations, relevant, k)
            )
            results[k]["ndcg"].append(
                ndcg_at_k(recommendations, relevant, k)
            )

    if evaluated_customers == 0:
        raise ValueError("No customers received recommendations.")

    report = {
        "model": "Item-Based Collaborative Filtering",
        "split": "Global chronological 80/20 date split",
        "cutoff_date": str(cutoff_date.date()),
        "training_transactions": int(len(train)),
        "test_transactions": int(len(test)),
        "customers_with_recommendations": evaluated_customers,
        "customers_without_recommendations": customers_without_recommendations,
        "metrics": {},
    }

    for k, values in results.items():
        report["metrics"][f"@{k}"] = {
            metric: round(sum(scores) / len(scores), 5)
            for metric, scores in values.items()
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_DIR / "collaborative_evaluation.json",
        "w",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nCOLLABORATIVE FILTERING EVALUATION")
    print("=" * 55)
    print(f"Customers evaluated: {evaluated_customers:,}")
    print(
        "Customers without recommendations: "
        f"{customers_without_recommendations:,}"
    )

    for k, metrics in report["metrics"].items():
        print(f"\n{k}")
        for metric, score in metrics.items():
            print(f"  {metric}: {score:.5f}")

    print("\nReport saved to reports/collaborative_evaluation.json")


if __name__ == "__main__":
    main()
