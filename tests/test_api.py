from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["documentation"] == "/docs"


def test_product_search():
    products = pd.DataFrame([
        {
            "StockCode": "84750B",
            "Description": "BLACK GLASS CAKE STAND",
            "similarity": 0.85,
        }
    ])

    with patch(
        "api.routes.products.get_search_resources",
        return_value=(object(), pd.DataFrame(), np.zeros((1, 2))),
    ), patch(
        "api.routes.products.search_products",
        return_value=products,
    ):
        response = client.get(
            "/products/search",
            params={"query": "cake stand", "top_k": 5},
        )

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["results"][0]["StockCode"] == "84750B"


def test_product_search_rejects_empty_query():
    response = client.get(
        "/products/search",
        params={"query": ""},
    )
    assert response.status_code == 422


def test_recommendation_for_unknown_customer():
    with patch(
        "api.routes.recommendations.load_recommendation_resources",
        return_value=(None, None, {}, {}, {17850}),
    ):
        response = client.get("/recommendations/999999")

    assert response.status_code == 404


def test_recommendation_returns_products():
    with patch(
        "api.routes.recommendations.load_recommendation_resources",
        return_value=(
            None,
            ["P001", "P002"],
            {17850: {"P003"}},
            {
                "P001": "PRODUCT ONE",
                "P002": "PRODUCT TWO",
            },
            {17850},
        ),
    ), patch(
        "api.routes.recommendations.recommend_for_customer",
        return_value=["P001", "P002"],
    ):
        response = client.get("/recommendations/17850")

    assert response.status_code == 200

    data = response.json()
    assert data["customer_id"] == 17850
    assert data["count"] == 2
    assert data["recommendations"][0]["stock_code"] == "P001"
    assert data["recommendations"][0]["description"] == "PRODUCT ONE"
    assert data["recommendations"][1]["rank"] == 2


def test_forecast_for_unknown_product():
    with patch(
        "api.routes.forecasting.load_forecasting_resources",
        return_value=(None, pd.DataFrame(), {"15036"}, {}),
    ):
        response = client.get("/forecast/999999")

    assert response.status_code == 404


def test_forecast_returns_non_negative_prediction():
    history = pd.DataFrame({
        "Date": pd.date_range("2026-01-01", periods=30, freq="D"),
        "StockCode": ["15036"] * 30,
        "demand": list(range(1, 31)),
    })

    captured_features = {}

    class MockModel:
        def predict(self, features):
            captured_features["row"] = features.iloc[0].to_dict()
            return np.array([-5.0])

    with patch(
        "api.routes.forecasting.load_forecasting_resources",
        return_value=(
            MockModel(),
            history,
            {"15036"},
            {"15036": "TEST PRODUCT"},
        ),
    ):
        response = client.get("/forecast/15036")

    assert response.status_code == 200

    features = captured_features["row"]

    assert features["StockCode"] == "15036"
    assert features["lag_1"] == 30
    assert features["lag_7"] == 24
    assert features["lag_14"] == 17
    assert features["lag_28"] == 3
    assert features["rolling_mean_7"] == 27
    assert features["rolling_mean_28"] == 16.5
    assert features["day_of_week"] == 5
    assert features["month"] == 1
    assert features["day_of_month"] == 31
    assert features["is_weekend"] == 1

    assert response.json()["predicted_demand"] == 0
    assert response.json()["estimated_units"] == 0
    assert response.json()["description"] == "TEST PRODUCT"


def test_forecast_rejects_insufficient_history():
    history = pd.DataFrame({
        "Date": pd.date_range("2026-01-01", periods=20, freq="D"),
        "StockCode": ["15036"] * 20,
        "demand": [10] * 20,
    })

    with patch(
        "api.routes.forecasting.load_forecasting_resources",
        return_value=(
            None,
            history,
            {"15036"},
            {"15036": "TEST PRODUCT"},
        ),
    ):
        response = client.get("/forecast/15036")

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Insufficient historical demand for forecasting."
    )


def test_recommendation_rejects_invalid_top_k():
    response = client.get(
        "/recommendations/17850",
        params={"top_k": 25},
    )

    assert response.status_code == 422


def test_product_search_rejects_invalid_top_k():
    response = client.get(
        "/products/search",
        params={"query": "cake stand", "top_k": 25},
    )

    assert response.status_code == 422
