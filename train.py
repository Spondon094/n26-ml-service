# ============================================================
# N26 ML Service — Training Script with MLflow Tracking
# Trains income and expenses regression models and logs
# all experiments to MLflow for comparison and reproducibility
# ============================================================

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

import warnings
warnings.filterwarnings('ignore')

# ── Paths ────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = Path(r'C:\Users\49176\Downloads\Strata_Projects\N26')
MODEL_DIR  = BASE_DIR / 'model'
MODEL_DIR.mkdir(exist_ok=True)

# ============================================================
# STEP 1 — Load Data
# ============================================================
print("Loading data...")
df_txn     = pd.read_csv(DATA_DIR / 'transactions_data_training.csv')
df_types   = pd.read_csv(DATA_DIR / 'transaction_types.csv')
df_mcc     = pd.read_csv(DATA_DIR / 'mcc_group_definition.csv')
df_profile = pd.read_csv(DATA_DIR / 'user_profile.csv')

# ============================================================
# STEP 2 — Clean Transactions
# ============================================================
print("Cleaning data...")
df_txn = df_txn.drop(columns=['dataset_transaction', 'dataset_user'])
df_txn['transaction_date'] = pd.to_datetime(df_txn['transaction_date'])
df_txn['mcc_group'] = df_txn['mcc_group'].replace('NA', np.nan)

# Map direction and filter
direction_map = df_types.set_index('type')['direction'].to_dict()
df_txn['direction'] = df_txn['transaction_type'].map(direction_map)
SHADOW_TYPES = ['AL', 'AU', 'BUS', 'BRU']
df_valid = df_txn[
    df_txn['direction'].isin(['In', 'Out']) &
    ~df_txn['transaction_type'].isin(SHADOW_TYPES)
].copy()

# Clean profile
df_profile_clean = df_profile.drop(columns=['age_band'], errors='ignore')

# ============================================================
# STEP 3 — Temporal Split & Targets
# ============================================================
FEAT_START = '2016-02-01'
FEAT_END   = '2016-05-31'
TGT_START  = '2016-06-01'
TGT_END    = '2016-07-31'

df_feat = df_valid[
    (df_valid['transaction_date'] >= FEAT_START) &
    (df_valid['transaction_date'] <= FEAT_END)
]
df_tgt = df_valid[
    (df_valid['transaction_date'] >= TGT_START) &
    (df_valid['transaction_date'] <= TGT_END)
]

model_users = sorted(df_feat['user_id'].unique())

tgt_in  = df_tgt[df_tgt['direction'] == 'In'].groupby('user_id')['amount_n26_currency'].sum()
tgt_out = df_tgt[df_tgt['direction'] == 'Out'].groupby('user_id')['amount_n26_currency'].sum()

targets = pd.DataFrame(index=model_users)
targets.index.name = 'user_id'
targets['total_income']   = tgt_in.reindex(model_users).fillna(0)
targets['total_expenses'] = tgt_out.reindex(model_users).fillna(0)

# ============================================================
# STEP 4 — Feature Engineering
# ============================================================
print("Engineering features...")

def engineer_features(df_feat, user_ids):
    features = pd.DataFrame(index=user_ids)
    features.index.name = 'user_id'

    features['n_transactions'] = df_feat.groupby('user_id').size()

    dir_counts = df_feat.groupby(['user_id', 'direction']).size().unstack(fill_value=0)
    for d in ['In', 'Out']:
        features[f'n_txn_{d.lower()}'] = dir_counts.get(d, 0)

    type_counts = df_feat.groupby(['user_id', 'transaction_type']).size().unstack(fill_value=0)
    for tt in type_counts.columns:
        features[f'n_type_{tt}'] = type_counts[tt]

    for direction in ['In', 'Out']:
        subset = df_feat[df_feat['direction'] == direction]
        grp = subset.groupby('user_id')['amount_n26_currency']
        d = direction.lower()
        features[f'amount_{d}_sum']    = grp.sum()
        features[f'amount_{d}_mean']   = grp.mean()
        features[f'amount_{d}_median'] = grp.median()
        features[f'amount_{d}_std']    = grp.std()
        features[f'amount_{d}_max']    = grp.max()

    mcc_valid = df_feat[df_feat['mcc_group'].notna()]
    if len(mcc_valid) > 0:
        mcc_counts = mcc_valid.groupby(['user_id', 'mcc_group']).size().unstack(fill_value=0)
        for mcc in mcc_counts.columns:
            features[f'mcc_{int(mcc)}'] = mcc_counts[mcc]
        features['n_mcc_categories'] = mcc_valid.groupby('user_id')['mcc_group'].nunique()
        features['dominant_mcc'] = (
            mcc_valid.groupby('user_id')['mcc_group']
            .agg(lambda x: x.mode().min())
            .astype(int).astype(str)
        )

    date_stats = df_feat.groupby('user_id')['transaction_date'].agg(['min', 'max'])
    features['activity_span_days'] = (date_stats['max'] - date_stats['min']).dt.days
    features['txn_per_day'] = features['n_transactions'] / (features['activity_span_days'] + 1)

    df_fc = df_feat.copy()
    df_fc['month'] = df_fc['transaction_date'].dt.month
    features['n_active_months'] = df_fc.groupby('user_id')['month'].nunique()
    features['in_out_ratio']    = features['n_txn_in'] / (features['n_txn_out'] + 1)

    pt_col = features['n_type_PT'] if 'n_type_PT' in features.columns else 0
    features['pct_card_txns'] = pt_col / (features['n_transactions'] + 1)

    df_fc['is_weekend'] = df_fc['transaction_date'].dt.dayofweek >= 5
    features['weekend_ratio'] = df_fc.groupby('user_id')['is_weekend'].mean()

    out_monthly = df_feat[df_feat['direction'] == 'Out'].copy()
    out_monthly['month_num'] = out_monthly['transaction_date'].dt.month
    monthly_totals = (
        out_monthly.groupby(['user_id', 'month_num'])['amount_n26_currency']
        .sum().reset_index()
    )

    def _slope(g):
        if len(g) < 3:
            return 0.0
        x = g['month_num'].values.astype(float)
        y = g['amount_n26_currency'].values.astype(float)
        return np.polyfit(x, y, 1)[0]

    features['spending_slope'] = (
        monthly_totals.groupby('user_id').apply(_slope, include_groups=False)
    )

    out_amt = df_feat[df_feat['direction'] == 'Out'].groupby('user_id')['amount_n26_currency']
    features['txn_size_cv'] = out_amt.std() / (out_amt.mean() + 1)

    if 'dominant_mcc' in features.columns:
        features['dominant_mcc'] = features['dominant_mcc'].fillna('unknown')

    return features.fillna(0)


txn_features = engineer_features(df_feat, model_users)
df_model = (
    txn_features.reset_index()
    .merge(df_profile_clean, on='user_id', how='left')
    .merge(targets.reset_index(), on='user_id', how='left')
)
print(f"Model DataFrame: {df_model.shape}")

# ============================================================
# STEP 5 — Prepare Features & Split
# ============================================================
categorical_features = [
    'country', 'employment_status',
    'industry', 'income_band', 'dominant_mcc',
]
categorical_features_income   = [f for f in categorical_features if f != 'income_band']
categorical_features_expenses = list(categorical_features)
target_names = ['total_income', 'total_expenses']

numeric_features = [
    c for c in df_model.select_dtypes(include=[np.number]).columns
    if c not in target_names
]

all_features = numeric_features + categorical_features
X          = df_model.set_index('user_id')[all_features].copy()
y_income   = df_model.set_index('user_id')['total_income']
y_expenses = df_model.set_index('user_id')['total_expenses']

X_train, X_temp, yi_train, yi_temp, ye_train, ye_temp = train_test_split(
    X, y_income, y_expenses, test_size=0.30, random_state=42
)
X_val, X_test, yi_val, yi_test, ye_val, ye_test = train_test_split(
    X_temp, yi_temp, ye_temp, test_size=0.50, random_state=42
)
X_trainval     = pd.concat([X_train, X_val])
yi_trainval    = pd.concat([yi_train, yi_val])
ye_trainval    = pd.concat([ye_train, ye_val])

# ============================================================
# STEP 6 — Preprocessor & Pipeline
# ============================================================
SKL_SPARSE_KW = {'sparse_output': False}

def make_preprocessor(cat_feats):
    return ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(
            drop='first',
            handle_unknown='infrequent_if_exist',
            min_frequency=10,
            **SKL_SPARSE_KW,
        ), cat_feats),
    ], remainder='drop')

def build_pipeline(model, target='expenses'):
    cat = categorical_features_income if target == 'income' else categorical_features_expenses
    return Pipeline([
        ('preprocess', make_preprocessor(cat)),
        ('model', clone(model)),
    ])

# ============================================================
# STEP 7 — Models
# ============================================================
models = {
    'Baseline_Mean':     DummyRegressor(strategy='mean'),
    'Baseline_Median':   DummyRegressor(strategy='median'),
    'Linear_Regression': LinearRegression(),
    'Ridge':             Ridge(alpha=1.0),
    'Lasso':             Lasso(alpha=1.0),
    'ElasticNet':        ElasticNet(alpha=1.0, l1_ratio=0.5),
    'Decision_Tree':     DecisionTreeRegressor(max_depth=10, random_state=42),
    'Random_Forest':     RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
    'Gradient_Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42),
}

# ============================================================
# STEP 8 — Train & Log with MLflow
# ============================================================
import joblib

# Set experiment name
mlflow.set_experiment("N26 Income & Expenses Prediction")

print("\nTraining models and logging to MLflow...")

best_models = {'income': None, 'expenses': None}
best_mae    = {'income': float('inf'), 'expenses': float('inf')}

for target, y_tr, y_val, y_te in [
    ('income',   yi_train, yi_val, yi_test),
    ('expenses', ye_train, ye_val, ye_test),
]:
    print(f"\n── Target: {target} ──")

    for model_name, model in models.items():
        with mlflow.start_run(run_name=f"{model_name}_{target}"):

            # ── Log parameters ───────────────────────────
            mlflow.log_param("model",      model_name)
            mlflow.log_param("target",     target)
            mlflow.log_param("n_features", len(all_features))
            mlflow.log_param("train_size", len(X_train))

            # Log model hyperparameters
            params = model.get_params()
            for k, v in params.items():
                mlflow.log_param(k, v)

            # ── Train ────────────────────────────────────
            pipe  = build_pipeline(model, target=target)
            y_fit = np.log1p(y_tr)
            pipe.fit(X_train, y_fit)

            # ── Evaluate on validation set ───────────────
            y_pred_raw = pipe.predict(X_val)
            y_pred     = np.maximum(np.expm1(y_pred_raw), 0)

            mae  = mean_absolute_error(y_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            r2   = r2_score(y_val, y_pred)

            # ── Log metrics ──────────────────────────────
            mlflow.log_metric("val_mae",  mae)
            mlflow.log_metric("val_rmse", rmse)
            mlflow.log_metric("val_r2",   r2)

            # ── Log model artifact ───────────────────────
            mlflow.sklearn.log_model(pipe, "model")

            print(f"  {model_name:22s} MAE={mae:8.1f}  R²={r2:+.3f}")

            # Track best model
            if mae < best_mae[target]:
                best_mae[target]    = mae
                best_models[target] = (model_name, pipe)

# ============================================================
# STEP 9 — Refit Best Models & Save
# ============================================================
print("\n── Refitting best models on train+val ──")

for target, y_tv, y_te in [
    ('income',   yi_trainval, yi_test),
    ('expenses', ye_trainval, ye_test),
]:
    best_name, best_pipe = best_models[target]
    model_obj = best_pipe.named_steps['model']

    # Fresh pipeline with same hyperparameters
    fresh = build_pipeline(
        type(model_obj)(**model_obj.get_params()),
        target=target,
    )
    fresh.fit(X_trainval, np.log1p(y_tv))

    # Final test evaluation
    y_pred = np.maximum(np.expm1(fresh.predict(X_test)), 0)
    mae    = mean_absolute_error(y_te, y_pred)
    r2     = r2_score(y_te, y_pred)

    print(f"  {target}: {best_name} | Test MAE={mae:.1f} | R²={r2:.4f}")

    # Save model
    model_path = MODEL_DIR / f'model_{target}.pkl'
    joblib.dump(fresh, model_path)
    print(f"  Saved: {model_path}")

print("\n✅ Training complete! Run: mlflow ui")