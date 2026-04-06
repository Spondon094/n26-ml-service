# 🚀 N26 ML Service

> An end-to-end MLOps pipeline that predicts future income and expenses
> for N26 bank users — from raw transaction data to a containerised,
> experiment-tracked REST API.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.10-0194E2?logo=mlflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)
![CI](https://github.com/Spondon094/n26-ml-service/actions/workflows/ci.yml/badge.svg)

---

## 📌 Problem

N26 is a digital bank operating across Europe. Given a user's
transaction history and demographic profile, can we predict how
much they will earn and spend in the following two months?

This is a **dual regression problem**:
- **Model A** → predict `total_income` per user
- **Model B** → predict `total_expenses` per user

Accurate predictions enable personalised financial insights,
proactive budgeting features, and early detection of financial
stress — all core to modern neobanking products.

---

## 📂 Dataset

Data sourced from the
[StrataScratch N26 project](https://platform.stratascratch.com).

| File | Description | Size |
|---|---|---|
| `transactions_data_training.csv` | 408,546 transactions across 10,000 users | ~8MB |
| `user_profile.csv` | Demographics — age, country, employment, income band | 9,470 rows |
| `transaction_types.csv` | Transaction type codes and flow direction | 23 types |
| `mcc_group_definition.csv` | Merchant category codes (17 categories) | 17 rows |

**Key dataset characteristics:**
- Date range: February 2016 — July 2016 (6 months)
- 9 distinct transaction types in the training data
- 5 countries: DE, AT, FR, ES, IE
- 17% of users were inactive in the target window (churned)

---

## 🏗️ Approach

### 1. Temporal Split Design
The most important design decision — using a
**feature window → target window** split:

Feb 2016 ──── Mar ──── Apr ──── May  │  Jun ──── Jul 2016
◄──────────── Feature Window ───────►│◄─── Target Window ──►
4 months of behaviour        │   2 months to predict

This mirrors real production ML — past behaviour predicts
future spending. A random split would leak future data into
features, producing artificially inflated metrics.

### 2. Feature Engineering
56 features engineered across 5 groups from the feature window:

| Group | Examples | Count |
|---|---|---|
| 📊 Counts | n_transactions, n_txn_in, n_type_PT | 12 |
| 💰 Amounts | amount_in_sum, amount_out_std, amount_out_max | 10 |
| 🏪 MCC Categories | mcc_1 (ATM) through mcc_17 (Business) | 18 |
| 📅 Temporal | activity_span_days, txn_per_day, n_active_months | 3 |
| 🧠 Behavioural | spending_slope, in_out_ratio, weekend_ratio | 5 |

Key behavioural features:
- `spending_slope` — linear trend in monthly outflow (is spending growing?)
- `in_out_ratio` — saver vs spender signal
- `txn_size_cv` — consistency of transaction amounts

### 3. Model Comparison
9 models compared on validation set for each target:

| Model | Expenses MAE | Expenses R² | Income MAE | Income R² |
|---|---|---|---|---|
| Baseline (Mean) | 378.2 | -0.196 | 343.6 | -0.287 |
| Linear Regression | 329.2 | -1.922 | 315.0 | -1.701 |
| Ridge | 329.4 | -1.926 | 314.8 | -1.698 |
| Lasso | 355.1 | -0.132 | 324.7 | -0.215 |
| ElasticNet | 309.7 | +0.081 | 298.3 | -0.056 |
| Decision Tree | 236.8 | +0.461 | 237.9 | +0.329 |
| Random Forest | 207.6 | +0.504 | 220.0 | +0.343 |
| **Gradient Boosting** | **203.2** | **+0.557** | 221.6 | +0.340 |
| — | — | — | **218.9** | **+0.349** |

**Winners:**
- 💚 Income → **Random Forest** (MAE=218, R²=0.369, +36% lift)
- ❤️ Expenses → **Gradient Boosting** (MAE=235, R²=0.430, +46% lift)

### 4. Production Pipeline

train.py → MLflow tracking → best models saved
│
▼
app/main.py (FastAPI)
│
▼
Docker container
│
▼
GitHub Actions CI

---

## 🔍 Key Findings

- 🌲 **Tree models dominated** — linear models scored negative R²
  because future spending is driven by non-linear feature
  interactions (e.g. employed_ft × high city_tier)
- 🔢 **`n_transactions` and `age`** are the strongest income
  predictors (combined ~50% of feature importance)
- 🏙️ **`city_tier`** is the #2 driver of expenses but only #7
  for income — urban users spend more but don't earn more
- 📉 **`spending_slope`** (temporal feature) ranked in top 15
  for both targets — past spending trends predict future spending
- 💳 **`income_band`** appears 3 times in expenses top 15 —
  how much you earn directly predicts how much you spend

---

## ⚠️ Challenges & How We Solved Them

### Challenge 1 — sklearn Version Mismatch
**Problem:** Model saved in Colab (sklearn 1.6.1) failed to
load in local venv (sklearn 1.8.0).

**Solution:** Pinned `scikit-learn==1.6.1` in `requirements.txt`
to ensure identical versions across environments.

---

### Challenge 2 — Docker Build Timeout
**Problem:** `pip install scikit-learn` timed out during
`docker build` due to large package size (~13.5MB).

**Solution:** Added `--timeout=300` flag to pip install in
Dockerfile to extend download timeout to 5 minutes.

---

### Challenge 3 — Model Files in CI
**Problem:** GitHub CI couldn't build Docker image because
`model/*.pkl` files are excluded from git (too large).

**Solution:** Replaced `COPY model/ ./model/` in Dockerfile
with `RUN mkdir -p ./model` and added `model/.gitkeep` to
preserve the folder structure in git.

---

### Challenge 4 — Zero-Inflated Targets
**Problem:** 17% of users had zero income AND zero expenses
in the target window (churned users), creating a bimodal
target distribution that hurt model performance.

**Solution:** Kept churned users in the dataset (realistic
real-world scenario) and used log1p transform on targets to
reduce the influence of the zero spike. A two-stage model
(classifier + regressor) is listed as future work.

---

### Challenge 5 — Linear Models Underperforming
**Problem:** Ridge and Linear Regression scored R² < 0,
worse than simply predicting the mean.

**Root cause:** The relationship between features and targets
is highly non-linear — employment status, city tier, and
spending patterns interact in ways linear models cannot capture.

**Solution:** Moved to tree-based ensembles (Random Forest,
Gradient Boosting) which handle non-linearities natively.

---

## 🚧 Limitations & Unsolved Problems

| Issue | Impact | Status |
|---|---|---|
| Short history (4 months) | Limited seasonal signal | ⏳ Needs more data |
| Zero-inflated targets (17% churn) | Noise floor on R² | ⏳ Future work |
| Under-prediction of high spenders | Poor tail accuracy | ⏳ Future work |
| Stationarity assumed across split | No seasonality modelling | ⏳ Future work |
| No hyperparameter tuning | Sub-optimal model configs | ⏳ Future work |

---

## 🗺️ Future Work

- [ ] **Two-stage model** — activity classifier (churned vs active)
  followed by amount regressor for zero-inflated targets
- [ ] **Hyperparameter tuning** — GridSearchCV or Optuna for
  Random Forest and Gradient Boosting
- [ ] **Feature ablation** — quantify how much demographics add
  beyond transaction history alone
- [ ] **Rolling prediction windows** — retrain monthly as new
  data arrives
- [ ] **AWS deployment** — ECS or EC2 with free tier
- [ ] **CD pipeline** — extend GitHub Actions to auto-deploy
  on merge to main

---

## ⚡ Quick Start

### Option 1 — Docker (recommended)

docker build -t n26-ml-service .
docker run -p 8000:8000 n26-ml-service

### Option 2 — Local

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload

Visit: `http://127.0.0.1:8000/docs`

---

## 🔌 API

### GET /
```json
{"status": "ok", "service": "N26 ML Predictor"}
```

### POST /predict
Returns predicted income and expenses in EUR given
user transaction and demographic features.

---

## 📁 Project Structure

n26-ml-service/
├── .github/
│   └── workflows/
│       └── ci.yml          ← GitHub Actions CI
├── app/
│   └── main.py             ← FastAPI application
├── model/
│   └── .gitkeep            ← models loaded separately
├── Dockerfile              ← container definition
├── requirements.txt        ← pinned dependencies
├── train.py                ← MLflow training script
└── README.md

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| 🐍 Language | Python 3.11 |
| ⚡ API | FastAPI + Uvicorn |
| 🤖 ML | Scikit-learn Pipelines |
| 📊 Tracking | MLflow 3.10 |
| 🐳 Container | Docker |
| ⚙️ CI | GitHub Actions |
| 📦 Serialisation | Joblib |

---

## 🔗 Related

📓 Training notebook:
[machine-learning-projects](https://github.com/Spondon094/machine-learning-projects)

