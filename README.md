# House price prediction
# Market 
name: house-price-prediction
description: >
  Build end-to-end house price prediction systems using machine learning.
  Use this skill whenever the user wants to predict property prices, build a
  real estate ML model, perform EDA on housing datasets, train regression
  models (Linear, Ridge, Lasso, XGBoost, Random Forest), evaluate model
  performance (RMSE, MAE, R²), engineer housing features, deploy a price
  estimator API, or create a real estate valuation dashboard. Trigger on any
  mention of "house price", "property valuation", "real estate prediction",
  "predict home value", "housing dataset", "Kaggle house prices", or
  "mortgage estimation". Always use this skill for any housing ML pipeline —
  even if the user only asks for "a quick model" or "just the EDA part".
---

# House Price Prediction — ML Build Guide

## What This Skill Builds

A complete **end-to-end machine learning pipeline** to predict house prices from
structured property features. Covers everything from raw data to a deployed
prediction API with an interactive dashboard.

---

## Pipeline Overview

```
Raw Data
   │
   ▼
1. EDA & Visualization          ← understand distributions, correlations
   │
   ▼
2. Data Cleaning                ← nulls, outliers, dtype fixes
   │
   ▼
3. Feature Engineering          ← new features, encode categoricals
   │
   ▼
4. Model Training               ← multiple algorithms, cross-validation
   │
   ▼
5. Evaluation & Selection       ← RMSE, MAE, R², feature importance
   │
   ▼
6. Deployment                   ← FastAPI endpoint + Streamlit dashboard
```

---

## Project Structure

```
house-price-prediction/
├── SKILL.md
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── config.py               ← paths, hyperparams, column lists
│   ├── preprocess.py           ← cleaning + feature engineering
│   ├── train.py                ← model training + evaluation
│   ├── predict.py              ← inference
│   └── api.py                  ← FastAPI prediction endpoint
├── models/
│   └── best_model.pkl
├── dashboard/
│   └── app.py                  ← Streamlit UI
├── requirements.txt
└── README.md
```

---

## Step 1 — Dataset

### Option A: Kaggle House Prices (Recommended for Learning)
```bash
kaggle competitions download -c house-prices-advanced-regression-techniques
unzip house-prices-advanced-regression-techniques.zip -d data/
```
81 features · 1,460 train rows · target: `SalePrice`

### Option B: Custom Dataset Minimum Columns
Your CSV should have at minimum:

| Column | Type | Description |
|---|---|---|
| `GrLivArea` | int | Above-ground living area (sq ft) |
| `BedroomAbvGr` | int | Number of bedrooms |
| `FullBath` | int | Full bathrooms |
| `YearBuilt` | int | Year constructed |
| `Neighborhood` | str | Location category |
| `OverallQual` | int | Overall quality (1–10) |
| `GarageCars` | int | Garage capacity |
| `TotalBsmtSF` | int | Basement area (sq ft) |
| `SalePrice` | float | **Target variable** |

---

## Step 2 — Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost \
            matplotlib seaborn plotly shap fastapi uvicorn streamlit \
            joblib kaggle
```

### `requirements.txt`
```
pandas>=2.0.0
numpy>=1.26.0
scikit-learn>=1.4.0
xgboost>=2.0.0
lightgbm>=4.3.0
catboost>=1.2.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.18.0
shap>=0.44.0
fastapi>=0.111.0
uvicorn>=0.30.0
streamlit>=1.35.0
joblib>=1.4.0
```

---

## Step 3 — Configuration

### `src/config.py`

```python
from pathlib import Path

BASE_DIR   = Path(__file__).parent.parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH  = DATA_DIR / "test.csv"
MODEL_PATH = MODEL_DIR / "best_model.pkl"

TARGET_COL = "SalePrice"
LOG_TARGET = True          # predict log(SalePrice) for better RMSE

# Numeric features to use
NUMERIC_FEATURES = [
    "GrLivArea", "TotalBsmtSF", "1