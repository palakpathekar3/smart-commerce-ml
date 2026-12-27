from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query

from src.embeddings.product_search import (
    load_product_search,
    search_products,
)

router = APIRouter(prefix="/products", tags=["Products"])


@lru_cache(maxsize=1)
def get_search_resources():
    return load_product_search()


@router.get("/search")
def product_search(
    query: str = Query(..., min_length=1),
    top_k: int = Query(default=5, ge=1, le=20),
):
    try:
        model, products, embeddings = get_search_resources()

        results = search_products(
            query=query,
            model=model,
            products=products,
            embeddings=embeddings,
            top_k=top_k,
        )

        return {
            "query": query,
            "count": len(results),
            "results": results.to_dict(orient="records"),
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
