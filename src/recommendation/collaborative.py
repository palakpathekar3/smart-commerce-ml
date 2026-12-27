from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/customer_transactions.csv"
MODEL_DIR = ROOT / "models"


def build_item_similarity(df):
    interactions = df[
        ["CustomerID", "StockCode"]
    ].drop_duplicates()

    customers = pd.Index(interactions["CustomerID"].unique())
    products = pd.Index(interactions["StockCode"].unique())

    customer_indices = customers.get_indexer(
        interactions["CustomerID"]
    )
    product_indices = products.get_indexer(
        interactions["StockCode"]
    )

    matrix = csr_matrix(
        (
            np.ones(len(interactions), dtype=np.float32),
            (customer_indices, product_indices),
        ),
        shape=(len(customers), len(products)),
    )

    similarity = cosine_similarity(
        matrix.T,
        dense_output=False,
    ).tocsr()

    return similarity, customers, products


def recommend_for_customer(
    customer_id,
    train_items,
    similarity,
    products,
    top_k=10,
):
    seen = train_items.get(customer_id, set())

    if not seen:
        return []

    product_to_index = {
        product: index
        for index, product in enumerate(products)
    }

    seen_indices = [
        product_to_index[item]
        for item in seen
        if item in product_to_index
    ]

    if not seen_indices:
        return []

    # Sum similarities between previously purchased products
    # and all other products.
    scores = np.asarray(
        similarity[seen_indices].sum(axis=0)
    ).ravel()

    # Never recommend products already purchased.
    scores[seen_indices] = 0.0

    # Only recommend products with a positive similarity score.
    candidate_indices = np.flatnonzero(scores > 0)

    if len(candidate_indices) == 0:
        return []

    ranked_indices = candidate_indices[
        np.argsort(scores[candidate_indices])[::-1]
    ][:top_k]

    return products.take(ranked_indices).tolist()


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

    # Use the same global chronological split as evaluation.
    df["Date"] = df["InvoiceDate"].dt.normalize()
    unique_dates = sorted(df["Date"].dropna().unique())

    cutoff_index = int(len(unique_dates) * 0.8)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])

    train = df[df["Date"] < cutoff_date].copy()

    print(f"Training transactions: {len(train):,}")
    print(f"Cutoff date: {cutoff_date.date()}")

    print("\nBuilding customer-product interaction matrix...")

    similarity, customers, products = build_item_similarity(train)

    print(f"Customers: {len(customers):,}")
    print(f"Products: {len(products):,}")
    print(f"Similarity matrix: {similarity.shape}")
    print(f"Non-zero similarities: {similarity.nnz:,}")

    train_items = (
        train.groupby("CustomerID")["StockCode"]
        .apply(set)
        .to_dict()
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Demonstrate recommendations for one customer with history.
    sample_customer = next(iter(train_items))

    recommendations = recommend_for_customer(
        sample_customer,
        train_items,
        similarity,
        products,
        top_k=10,
    )

    print("\nSAMPLE CUSTOMER RECOMMENDATIONS")
    print("=" * 55)
    print(f"Customer ID: {sample_customer}")
    print(f"Previously purchased products: {len(train_items[sample_customer])}")
    print("Recommended products:")

    for rank, product in enumerate(recommendations, start=1):
        print(f"{rank}. {product}")

    print("\nCollaborative filtering model built successfully.")


if __name__ == "__main__":
    main()
