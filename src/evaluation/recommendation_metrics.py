from pathlib import Path
import json
import math

import pandas as pd

from src.recommendation.popularity import build_popularity_ranking


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/customer_transactions.csv"
REPORT_DIR = ROOT / "reports"


def precision_at_k(recommended, relevant, k):
    selected = recommended[:k]

    if not selected:
        return 0.0

    hits = len(set(selected) & relevant)
    return hits / len(selected)


def recall_at_k(recommended, relevant, k):
    if not relevant:
        return 0.0

    hits = len(set(recommended[:k]) & relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    selected = recommended[:k]

    dcg = sum(
        1 / math.log2(position + 2)
        for position, item in enumerate(selected)
        if item in relevant
    )

    ideal_hits = min(len(relevant), len(selected))

    if ideal_hits == 0:
        return 0.0

    idcg = sum(
        1 / math.log2(position + 2)
        for position in range(ideal_hits)
    )

    return dcg / idcg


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

    # Use calendar dates to avoid splitting a day.
    df["Date"] = df["InvoiceDate"].dt.normalize()

    unique_dates = sorted(df["Date"].dropna().unique())

    if len(unique_dates) < 2:
        raise ValueError("Not enough unique dates for temporal evaluation.")

    # First 80% of dates = training; remaining 20% = testing.
    cutoff_index = int(len(unique_dates) * 0.8)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])

    train = df[df["Date"] < cutoff_date].copy()
    test = df[df["Date"] >= cutoff_date].copy()

    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty dataset.")

    print(f"Training transactions: {len(train):,}")
    print(f"Test transactions: {len(test):,}")
    print(f"Training ends before: {cutoff_date.date()}")
    print(f"Testing starts on: {cutoff_date.date()}")

    # Popularity ranking is trained exclusively on past data.
    ranking = build_popularity_ranking(train)

    known_products = set(train["StockCode"].unique())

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

    results = {
        5: {"precision": [], "recall": [], "ndcg": []},
        10: {"precision": [], "recall": [], "ndcg": []},
        20: {"precision": [], "recall": [], "ndcg": []},
    }

    customers_with_history = 0
    evaluated_customers = 0
    customers_without_relevant_items = 0

    for customer_id, future_items in test_items.items():
        seen = train_items.get(customer_id, set())

        if not seen:
            continue

        customers_with_history += 1

        # Evaluate future purchases of previously known products
        # that the customer has not already purchased.
        relevant = (future_items & known_products) - seen

        if not relevant:
            customers_without_relevant_items += 1
            continue

        candidates = ranking.loc[
            ~ranking["StockCode"].isin(seen),
            "StockCode",
        ].tolist()

        if not candidates:
            continue

        evaluated_customers += 1

        for k in results:
            recommended = candidates[:k]

            results[k]["precision"].append(
                precision_at_k(recommended, relevant, k)
            )

            results[k]["recall"].append(
                recall_at_k(recommended, relevant, k)
            )

            results[k]["ndcg"].append(
                ndcg_at_k(recommended, relevant, k)
            )

    if evaluated_customers == 0:
        raise ValueError("No eligible customers found.")

    report = {
        "model": "Popularity Baseline",
        "split": "Global chronological 80/20 date split",
        "cutoff_date": str(cutoff_date.date()),
        "training_transactions": int(len(train)),
        "test_transactions": int(len(test)),
        "customers_with_training_history": customers_with_history,
        "customers_without_relevant_items": customers_without_relevant_items,
        "evaluated_customers": evaluated_customers,
        "metrics": {},
    }

    for k, values in results.items():
        report["metrics"][f"@{k}"] = {
            metric: round(sum(scores) / len(scores), 5)
            for metric, scores in values.items()
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_DIR / "popularity_evaluation.json",
        "w",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nPOPULARITY BASELINE EVALUATION")
    print("=" * 55)
    print(f"Cutoff date: {cutoff_date.date()}")
    print(f"Customers with history: {customers_with_history:,}")
    print(f"Customers evaluated: {evaluated_customers:,}")

    for k, metrics in report["metrics"].items():
        print(f"\n{k}")

        for metric, score in metrics.items():
            print(f"  {metric}: {score:.5f}")

    print("\nReport saved to reports/popularity_evaluation.json")


if __name__ == "__main__":
    main()
