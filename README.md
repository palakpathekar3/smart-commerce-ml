# Smart Commerce ML Platform

An end-to-end machine learning platform for e-commerce recommendations, semantic search, demand forecasting, and customer segmentation.

## Features

- Popularity-based and collaborative filtering recommendations.
- Semantic search using Sentence Transformers.
- Demand forecasting using Linear Regression, Random Forest, and XGBoost.
- Customer segmentation using K-Means and RFM features.
- FastAPI REST API.
- Docker deployment and Pytest tests.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| NLP | Sentence Transformers |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, HTTPX |
| Deployment | Docker, Docker Compose |
| Dependency Management | uv |

## Architecture

```text
Online Retail Dataset
        |
        v
Data Cleaning and Feature Engineering
        |
        +----------+----------+
        |          |          |
        v          v          v
 Recommendations Forecasting Segmentation
        |          |          |
        v          v          v
 Collaborative  Random      K-Means
 Filtering      Forest      RFM
        |        XGBoost
        v
 Semantic Product Search
        |
        v
 FastAPI -> Docker -> REST API Clients
```

## Recommendation Evaluation

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 0.04153 | 0.01883 | 0.04457 |
| Collaborative Filtering | 0.07295 | 0.04469 | 0.08700 |

Collaborative filtering outperformed the popularity baseline on all three reported metrics.

## Demand Forecasting Evaluation

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 84.73 | 237.85 | -0.0539 |
| Random Forest | 82.81 | 218.76 | 0.1084 |
| XGBoost | 83.92 | 223.59 | 0.0686 |

Random Forest achieved the lowest MAE. Forecasting performance remains modest.

## Semantic Product Search

- Embedding model: all-MiniLM-L6-v2
- Product catalog: 3,922 unique products
- Embedding dimensions: 384
- Similarity metric: cosine similarity

Cosine similarity scores indicate semantic similarity; they are not probabilities. Formal relevance benchmarking remains future work.

## Customer Segmentation

K-Means clustering uses RFM and additional customer behavior features. Two clusters were selected using silhouette analysis, with a score of 0.3545.

These segments describe historical customer behavior, not future predictions.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Health check |
| GET | / | API information |
| GET | /products/search | Semantic product search |
| GET | /recommendations/{customer_id} | Customer recommendations |
| GET | /forecast/{stock_code} | Demand forecast |

Interactive API documentation: http://localhost:8000/docs

### Example Requests

- Health: `curl http://localhost:8000/health`
- Search: `curl "http://localhost:8000/products/search?query=cake%20stand"`
- Recommendations: `curl http://localhost:8000/recommendations/17850`
- Forecast: `curl http://localhost:8000/forecast/15036`

## Local Setup

Requirements: Python 3.12 and uv.

```bash
uv sync
uv run uvicorn api.main:app --reload
```

API: http://localhost:8000

## Docker Deployment

Build and start the application:

```bash
docker compose up --build -d
```

Check container status:

```bash
docker compose ps
```

Stop the application:

```bash
docker compose down
```

Data and trained model artifacts are expected locally and are not bundled in this repository.

## Tests

Run the automated test suite:

```bash
uv run pytest -v
```

Latest recorded result: 11 tests passed.

## Limitations

- Dataset is historical and ends on 2011-12-09.
- Forecasts are historical backtest outputs, not current demand predictions.
- Forecasting accuracy remains modest.
- Semantic search has no formal relevance benchmark yet.
- Customer segments are descriptive, not predictive.
- Data and trained model artifacts are excluded from Git.

## Future Improvements

- Build a Streamlit analytics dashboard.
- Benchmark API latency and resource usage.
- Improve forecasting validation.
- Add semantic search relevance evaluation.
- Explore model serving and monitoring.

## Author

**Palak Pathekar**

GitHub: https://github.com/palakpathekar3
