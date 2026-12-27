from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data/processed/clean_transactions.csv"
REPORT_DIR = ROOT / "reports"
FEATURE_DIR = ROOT / "data/features"


def main():
    print("Loading cleaned transactions...")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["InvoiceDate"],
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {df.shape[1]}")

    # 1. Basic dataset statistics
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "unique_invoices": int(df["InvoiceNo"].nunique()),
        "unique_products": int(df["StockCode"].nunique()),
        "unique_customers": int(df["CustomerID"].nunique()),
        "date_min": str(df["InvoiceDate"].min()),
        "date_max": str(df["InvoiceDate"].max()),
        "total_quantity": int(df["Quantity"].sum()),
        "total_revenue": round(float(df["Revenue"].sum()), 2),
        "average_unit_price": round(float(df["UnitPrice"].mean()), 2),
        "missing_values": {
            column: int(count)
            for column, count in df.isna().sum().items()
        },
    }

    # 2. Daily overall demand
    daily_demand = (
        df.assign(Date=df["InvoiceDate"].dt.floor("D"))
        .groupby("Date")
        .agg(
            total_quantity=("Quantity", "sum"),
            total_revenue=("Revenue", "sum"),
            unique_products=("StockCode", "nunique"),
            unique_customers=("CustomerID", "nunique"),
            invoice_count=("InvoiceNo", "nunique"),
        )
        .reset_index()
    )

    daily_demand.to_csv(
        FEATURE_DIR / "daily_demand.csv",
        index=False,
    )

    # 3. Daily demand per product
    product_daily = (
        df.assign(Date=df["InvoiceDate"].dt.floor("D"))
        .groupby(["Date", "StockCode"])
        .agg(
            quantity=("Quantity", "sum"),
            revenue=("Revenue", "sum"),
        )
        .reset_index()
    )

    product_daily.to_csv(
        FEATURE_DIR / "product_daily_demand.csv",
        index=False,
    )

    # 4. Monthly sales
    monthly_sales = (
        df.assign(Month=df["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("Month")
        .agg(
            quantity=("Quantity", "sum"),
            revenue=("Revenue", "sum"),
            invoice_count=("InvoiceNo", "nunique"),
        )
        .reset_index()
    )

    monthly_sales.to_csv(
        REPORT_DIR / "monthly_sales.csv",
        index=False,
    )

    # 5. Top products by quantity
    top_products = (
        df.groupby("StockCode")
        .agg(
            description=("Description", "first"),
            quantity_sold=("Quantity", "sum"),
            revenue=("Revenue", "sum"),
            invoice_count=("InvoiceNo", "nunique"),
        )
        .sort_values("quantity_sold", ascending=False)
        .head(20)
        .reset_index()
    )

    top_products.to_csv(
        REPORT_DIR / "top_products.csv",
        index=False,
    )

    # 6. Customer purchasing behaviour
    customer_summary = (
        df[df["CustomerID"].notna()]
        .groupby("CustomerID")
        .agg(
            orders=("InvoiceNo", "nunique"),
            products_purchased=("StockCode", "nunique"),
            total_quantity=("Quantity", "sum"),
            total_spend=("Revenue", "sum"),
        )
    )

    summary["customer_metrics"] = {
        "average_orders_per_customer": round(
            float(customer_summary["orders"].mean()), 2
        ),
        "average_customer_spend": round(
            float(customer_summary["total_spend"].mean()), 2
        ),
        "median_customer_spend": round(
            float(customer_summary["total_spend"].median()), 2
        ),
    }

    # 7. Save summary
    with open(REPORT_DIR / "eda_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\nEDA SUMMARY")
    print("=" * 45)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nTOP 10 PRODUCTS BY QUANTITY")
    print(top_products.head(10).to_string(index=False))

    print("\nMONTHLY SALES")
    print(monthly_sales.to_string(index=False))

    print("\nEDA completed successfully.")
    print("Generated daily and product-level demand datasets.")


if __name__ == "__main__":
    main()
