from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_FILE = ROOT / "data/features/product_embeddings.npy"
METADATA_FILE = ROOT / "data/features/product_embedding_metadata.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_product_search():
    embeddings = np.load(EMBEDDING_FILE)

    products = pd.read_csv(
        METADATA_FILE,
        dtype={"StockCode": "string"},
    )

    if len(products) != len(embeddings):
        raise ValueError("Embedding and metadata row counts do not match.")

    model = SentenceTransformer(MODEL_NAME)

    return model, products, embeddings


def search_products(query, model, products, embeddings, top_k=5):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    similarities = embeddings @ query_embedding

    top_indices = np.argsort(-similarities)[:top_k]

    results = products.iloc[top_indices].copy()
    results["similarity"] = similarities[top_indices]

    return results.reset_index(drop=True)


def main():
    print("Loading product search system...")

    model, products, embeddings = load_product_search()

    query = "cake stand"

    results = search_products(
        query,
        model,
        products,
        embeddings,
        top_k=10,
    )

    print(f"\nSEARCH QUERY: {query}")
    print("=" * 75)

    print(
        results[
            ["StockCode", "Description", "similarity"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
