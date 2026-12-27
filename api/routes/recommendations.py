from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, Query

from src.recommendation.collaborative import (
    DATA_FILE,
    build_item_similarity,
    recommend_for_customer,
)

from src.embeddings.product_search import METADATA_FILE

router = APIRouter(
    prefix="/recommendations",
    tags=["Recommendations"],
)


@lru_cache(maxsize=1)
def load_recommendation_resources():
    print("Loading collaborative filtering resources...")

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

    # Keep the same chronological split used during evaluation.
    df["Date"] = df["InvoiceDate"].dt.normalize()
    unique_dates = sorted(df["Date"].dropna().unique())

    cutoff_index = int(len(unique_dates) * 0.8)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])

    train = df[df["Date"] < cutoff_date].copy()

    similarity, customers, products = build_item_similarity(train)

    train_items = (
        train.groupby("CustomerID")["StockCode"]
        .apply(set)
        .to_dict()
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

    known_customers = set(
        df["CustomerID"].dropna().astype(int).unique()
    )

    print("Collaborative filtering resources loaded.")

    return (
        similarity,
        products,
        train_items,
        product_lookup,
        known_customers,
    )


@router.get("/{customer_id}")
def get_recommendations(
    customer_id: int,
    top_k: int = Query(default=10, ge=1, le=20),
):
    (
        similarity,
        products,
        train_items,
        product_lookup,
        known_customers,
    ) = load_recommendation_resources()

    if customer_id not in known_customers:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=404,
            detail="Customer ID not found in the dataset.",
        )

    recommended_codes = recommend_for_customer(
        customer_id=customer_id,
        train_items=train_items,
        similarity=similarity,
        products=products,
        top_k=top_k,
    )

    recommendations = [
        {
            "rank": rank,
            "stock_code": str(code),
            "description": product_lookup.get(
                str(code),
                "Description unavailable",
            ),
        }
        for rank, code in enumerate(recommended_codes, start=1)
    ]

    return {
        "customer_id": customer_id,
        "count": len(recommendations),
        "message": (
            "Recommendations generated successfully."
            if recommendations
            else "No recommendation history available for this customer."
        ),
        "recommendations": recommendations,
    }
