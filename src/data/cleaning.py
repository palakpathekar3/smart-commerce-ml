from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data/raw/Online Retail.xlsx"
PROCESSED_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports"


def load_data() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")

    df = pd.read_excel(RAW_FILE)

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
    ]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    return df


def clean_data(df: pd.DataFrame):
    original_count = len(df)

    # Remove exact duplicate records.
    df = df.drop_duplicates().copy()
    duplicates_removed = original_count - len(df)

    # Normalize data types.
    df["InvoiceNo"] = df["InvoiceNo"].astype("string").str.strip()
    df["StockCode"] = df["StockCode"].astype("string").str.strip()
    df["Description"] = df["Description"].astype("string").str.strip()
    df["Country"] = df["Country"].astype("string").str.strip()

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(
        df["CustomerID"], errors="coerce"
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    # Identify cancellations before filtering transactions.
    cancellation_mask = (
        df["InvoiceNo"].str.startswith("C", na=False)
    )

    cancellations = df[cancellation_mask].copy()
    normal_transactions = df[~cancellation_mask].copy()

    # Identify returns and invalid transaction quantities.
    return_mask = normal_transactions["Quantity"] < 0

    returns = normal_transactions[return_mask].copy()
    normal_transactions = normal_transactions[~return_mask].copy()

    # Identify rows missing essential transaction information.
    essential_missing = normal_transactions[
        ["InvoiceNo", "StockCode", "InvoiceDate",
         "Quantity", "UnitPrice"]
    ].isna().any(axis=1)

    invalid_missing = normal_transactions[essential_missing].copy()
    normal_transactions = normal_transactions[~essential_missing].copy()

    # Reject zero or negative quantity and unit prices.
    invalid_values = (
        (normal_transactions["Quantity"] <= 0)
        | (normal_transactions["UnitPrice"] <= 0)
    )

    invalid_numeric = normal_transactions[invalid_values].copy()
    normal_transactions = normal_transactions[~invalid_values].copy()

    # Missing descriptions are retained but explicitly marked.
    normal_transactions["Description"] = (
        normal_transactions["Description"].fillna("Unknown product")
    )

    normal_transactions["CustomerID"] = (
        normal_transactions["CustomerID"].astype("Int64")
    )

    # Calculate revenue.
    normal_transactions["Revenue"] = (
        normal_transactions["Quantity"]
        * normal_transactions["UnitPrice"]
    )

    # Customer-specific data for recommendation models.
    customer_transactions = normal_transactions[
        normal_transactions["CustomerID"].notna()
    ].copy()

    # Combine excluded records for auditing.
    excluded = pd.concat(
        [
            cancellations,
            returns,
            invalid_missing,
            invalid_numeric,
        ],
        ignore_index=True,
    )

    # Data quality report.
    report = {
        "original_rows": int(original_count),
        "duplicate_rows_removed": int(duplicates_removed),
        "cancellation_rows": int(len(cancellations)),
        "return_rows": int(len(returns)),
        "invalid_missing_rows": int(len(invalid_missing)),
        "invalid_numeric_rows": int(len(invalid_numeric)),
        "clean_sales_rows": int(len(normal_transactions)),
        "customer_identified_rows": int(len(customer_transactions)),
        "missing_customer_rows": int(
            normal_transactions["CustomerID"].isna().sum()
        ),
        "unique_products": int(
            normal_transactions["StockCode"].nunique()
        ),
        "unique_customers": int(
            customer_transactions["CustomerID"].nunique()
        ),
        "total_revenue": round(
            float(normal_transactions["Revenue"].sum()), 2
        ),
        "date_min": str(normal_transactions["InvoiceDate"].min()),
        "date_max": str(normal_transactions["InvoiceDate"].max()),
    }

    return normal_transactions, customer_transactions, excluded, report


def save_outputs(
    sales: pd.DataFrame,
    customer_sales: pd.DataFrame,
    excluded: pd.DataFrame,
    report: dict,
):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    sales.to_csv(
        PROCESSED_DIR / "clean_transactions.csv",
        index=False,
    )

    customer_sales.to_csv(
        PROCESSED_DIR / "customer_transactions.csv",
        index=False,
    )

    excluded.to_csv(
        PROCESSED_DIR / "excluded_transactions.csv",
        index=False,
    )

    with open(REPORT_DIR / "data_quality_report.json", "w") as file:
        json.dump(report, file, indent=4)

    print("\nDATA QUALITY REPORT")
    print("=" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nOutput files saved successfully.")


def main():
    print("Loading Online Retail dataset...")
    df = load_data()

    print(f"Loaded {len(df):,} rows.")

    print("\nCleaning transactions...")
    sales, customer_sales, excluded, report = clean_data(df)

    save_outputs(
        sales,
        customer_sales,
        excluded,
        report,
    )


if __name__ == "__main__":
    main()
