from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/customer_transactions.csv"
OUTPUT_DIR = ROOT / "models"


def build_popularity_ranking(df: pd.DataFrame) -> pd.DataFrame:
    ranking = (
        df.groupby("StockCode")
        .agg(
            description=("Description", "first"),
            unique_customers=("CustomerID", "nunique"),
            invoice_count=("InvoiceNo", "nunique"),
            total_quantity=("Quantity", "sum"),
            total_revenue=("Revenue", "sum"),
        )
        .reset_index()
        .sort_values(
            by=[
                "unique_customers",
                "invoice_count",
                "total_quantity",
            ],
            ascending=False,
        )
        .reset_index(drop=True)
    )

    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking


def recommend_popular_products(
    ranking: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    return ranking.head(top_k)


def main():
    print("Loading customer transactions...")

    df = pd.read_csv(
        DATA_FILE,
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
        },
        low_memory=False,
    )

    print(f"Loaded {len(df):,} customer-identified transactions.")

    ranking = build_popularity_ranking(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ranking.to_csv(
        OUTPUT_DIR / "popularity_ranking.csv",
        index=False,
    )

    print("\nTOP 10 RECOMMENDED PRODUCTS")
    print("=" * 80)

    print(
        recommend_popular_products(ranking, top_k=10).to_string(
            index=False
        )
    )

    print("\nPopularity ranking saved to models/popularity_ranking.csv")


if __name__ == "__main__":
    main()
