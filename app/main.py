# ============================================================
# N26 ML Service — FastAPI Application
# Serves predictions for total income and total expenses
# given a user's transaction and demographic features.
# ============================================================

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ── Load trained models once at startup ─────────────────────
import os
BASE_DIR = Path(__file__).resolve().parent.parent

# In CI environment models won't exist — handle gracefully
if os.getenv("CI"):
    model_income   = None
    model_expenses = None
    print("⚠️  CI mode — models not loaded")
else:
    model_income   = joblib.load(BASE_DIR / "model" / "model_income.pkl")
    model_expenses = joblib.load(BASE_DIR / "model" / "model_expenses.pkl")

# ── Initialise FastAPI app ───────────────────────────────────
app = FastAPI(
    title="N26 Income & Expenses Predictor",
    description="Predicts future income and expenses for N26 users",
    version="1.0.0",
)

# ── Define input schema ──────────────────────────────────────
class UserFeatures(BaseModel):
    # ── Counts ───────────────────────────────────────────────
    n_transactions:  float
    n_txn_in:        float
    n_txn_out:       float
    n_type_PT:       float = 0
    n_type_CT:       float = 0
    n_type_DT:       float = 0
    n_type_DD:       float = 0
    n_type_FT:       float = 0
    n_type_DR:       float = 0
    n_type_BBU:      float = 0
    n_type_BUB:      float = 0
    n_type_TUB:      float = 0

    # ── Amounts (inflow) ─────────────────────────────────────
    amount_in_sum:    float = 0
    amount_in_mean:   float = 0
    amount_in_median: float = 0
    amount_in_std:    float = 0
    amount_in_max:    float = 0

    # ── Amounts (outflow) ────────────────────────────────────
    amount_out_sum:    float = 0
    amount_out_mean:   float = 0
    amount_out_median: float = 0
    amount_out_std:    float = 0
    amount_out_max:    float = 0

    # ── MCC categories (card spend by merchant type) ─────────
    mcc_1:  float = 0   # ATM
    mcc_2:  float = 0   # Groceries
    mcc_3:  float = 0   # Gastronomie
    mcc_4:  float = 0   # Shopping/Fashion
    mcc_5:  float = 0   # Home and DIY
    mcc_6:  float = 0   # Travel/Hotel
    mcc_7:  float = 0   # Transport
    mcc_8:  float = 0   # Automotive/Gas
    mcc_9:  float = 0   # Family/Children
    mcc_10: float = 0   # Entertainment
    mcc_11: float = 0   # Drugstore
    mcc_12: float = 0   # Finance
    mcc_13: float = 0   # Insurance
    mcc_14: float = 0   # Taxes and Fines
    mcc_15: float = 0   # Education
    mcc_16: float = 0   # Miscellaneous
    mcc_17: float = 0   # Business Expenses
    n_mcc_categories: float = 0

    # ── Temporal ─────────────────────────────────────────────
    activity_span_days: float = 0
    txn_per_day:        float = 0
    n_active_months:    float = 0

    # ── Behavioural ──────────────────────────────────────────
    in_out_ratio:   float = 0
    pct_card_txns:  float = 0
    weekend_ratio:  float = 0
    spending_slope: float = 0
    txn_size_cv:    float = 0

    # ── Demographics ─────────────────────────────────────────
    age:                 float
    city_tier:           float
    account_tenure_days: float
    country:             str
    employment_status:   str
    industry:            str
    income_band:         str
    dominant_mcc:        str = "0"

# ── Health check endpoint ────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "service": "N26 ML Predictor"}

# ── Prediction endpoint ──────────────────────────────────────
@app.post("/predict")
def predict(features: UserFeatures):
    if model_income is None or model_expenses is None:
        return {
            "error": "Models not loaded",
            "note": "Running in CI mode"
        }

    data = pd.DataFrame([features.model_dump()])
    pred_income   = model_income.predict(data)[0]
    pred_expenses = model_expenses.predict(data)[0]
    pred_income   = max(float(pred_income),   0)
    pred_expenses = max(float(pred_expenses), 0)

    return {
        "predicted_income":   round(pred_income,   2),
        "predicted_expenses": round(pred_expenses, 2),
        "currency":           "EUR",
    }
