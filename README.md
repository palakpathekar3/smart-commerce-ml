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

The demand forecasting task predicts next-day product-level demand using historical
sales and lag-based features. The initial model comparison used a chronological
80/20 date split.

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 84.73 | 237.85 | -0.0539 |
| Random Forest | 82.81 | 218.76 | 0.1084 |
| XGBoost | 83.92 | 223.59 | 0.0686 |

Random Forest achieved the lowest MAE among the three machine learning models.
Its R2 score is relatively low, so forecasting performance remains modest.

### Intermittent Demand Baselines

Rolling Croston and the Syntetos-Boylan Approximation (SBA) were evaluated
against Random Forest. Smoothing parameters were selected using a validation
period from 2011-08-06 to 2011-09-30:

- Croston: alpha = 0.1, selected by validation MAE.
- SBA: alpha = 0.2, selected by validation MAE.

Final holdout evaluation covers 2011-10-01 to 2011-12-09.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Random Forest | 82.81 | 218.76 | 94.03% |
| Croston (alpha=0.1) | 87.15 | 223.44 | 98.95% |
| SBA (alpha=0.2) | 87.79 | 229.44 | 99.69% |

Random Forest achieved the best aggregate holdout metrics. SBA performed
better than Croston on the validation period, but that improvement did not
carry over to the final holdout.

At product level, SBA achieved the lowest MAE for 9 of the 20 products,
while Random Forest achieved the lowest MAE for the other 11. These results
are exploratory and do not establish a general model-selection rule.

### Forecast Error Analysis

The final holdout contains 1,400 daily observations across 20 products.
Overall Random Forest WAPE was 94.03%. Error analysis showed different
patterns across demand levels: the model tended to overpredict normal-demand
observations and underpredict high and extreme demand observations.

Evaluation uses rolling one-day-ahead predictions: each forecast uses
previously observed actual demand, including actual observations from earlier
test days. This is not a recursive multi-day forecasting evaluation.

### Leakage-Aware Rolling-Origin Backtesting

To evaluate temporal stability, the forecasting pipeline was also tested
using five expanding-window backtesting folds. Each fold uses 28 test days,
with an initial training window of 206 days.

The top 20 products are selected independently in each fold using only
transactions available up to that fold's training cutoff. Lag and rolling
features are shifted to use previously observed demand only.

| Model | Pooled MAE | Pooled RMSE | Pooled R2 | Pooled WAPE |
|---|---:|---:|---:|---:|
| Linear Regression | 83.14 | 213.69 | -0.0738 | 100.55% |
| Random Forest | 83.88 | 199.08 | 0.0680 | 101.45% |
| XGBoost | 84.35 | 203.90 | 0.0224 | 102.01% |

Across the five folds:
- Linear Regression achieved the lowest mean fold MAE (83.14).
- Random Forest achieved the lowest mean fold RMSE (189.89).
- XGBoost achieved the lowest MAE in 3 of the 5 folds.
- No model consistently dominated across all metrics.

The pooled WAPE values above 100% indicate that the sum of absolute
prediction errors exceeded total actual demand. This highlights the
difficulty of forecasting intermittent and highly variable product demand.

This is a rolling one-day-ahead evaluation: actual demand observed on earlier
test days is available when constructing features for subsequent test days.
It does not represent recursive 28-day-ahead forecasting. Product selection
is repeated per fold to avoid using future product popularity information.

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

Latest recorded result: 19 tests passed (11 API tests and 8 forecasting tests).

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
- Expand rolling-origin backtesting across multiple time windows.
- Add semantic search relevance evaluation.
- Explore model serving and monitoring.

## Author

**Palak Pathekar**

GitHub: https://github.com/palakpathekar3
