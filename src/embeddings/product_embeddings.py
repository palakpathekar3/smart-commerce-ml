from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data/processed/clean_transactions.csv"
OUTPUT_DIR = ROOT / "data/features"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print("Loading product descriptions...")

    df = pd.read_csv(
        DATA_FILE,
        usecols=["StockCode", "Description"],
        dtype={"StockCode": "string", "Description": "string"},
        low_memory=False,
    )

    products = (
        df.dropna(subset=["StockCode", "Description"])
        .assign(Description=lambda x: x["Description"].str.strip())
    )

    products = products[
        products["Description"].str.len() > 0
    ]

    products = (
        products.groupby("StockCode", as_index=False)
        .agg(Description=("Description", "first"))
        .sort_values("StockCode")
        .reset_index(drop=True)
    )

    print(f"Unique products: {len(products):,}")

    print(f"\nLoading Hugging Face model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating product embeddings...")

    embeddings = model.encode(
        products["Description"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    embedding_file = OUTPUT_DIR / "product_embeddings.npy"
    metadata_file = OUTPUT_DIR / "product_embedding_metadata.csv"

    np.save(embedding_file, embeddings)
    products.to_csv(metadata_file, index=False)

    print("\nEMBEDDING SUMMARY")
    print("=" * 50)
    print(f"Products: {len(products):,}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Normalized: {np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)}")
    print(f"Embeddings: {embedding_file}")
    print(f"Metadata: {metadata_file}")


if __name__ == "__main__":
    main()
