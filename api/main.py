from fastapi import FastAPI

from api.routes.products import router as products_router
from api.routes.recommendations import router as recommendations_router
from api.routes.forecasting import router as forecasting_router

app = FastAPI(
    title="Smart Commerce ML API",
    description=(
        "Machine learning API for product recommendations, "
        "semantic product search, demand forecasting and customer segmentation."
    ),
    version="1.0.0",
)


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "service": "Smart Commerce ML API",
        "version": "1.0.0",
    }


@app.get("/", tags=["System"])
def root():
    return {
        "message": "Welcome to Smart Commerce ML API",
        "documentation": "/docs",
    }


app.include_router(products_router)
app.include_router(recommendations_router)
app.include_router(forecasting_router)
