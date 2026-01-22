"""
XGBoost training script for API abuse detection.
"""

import json
import joblib
import numpy as np
from datetime import datetime

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from features.feature_definitions import FEATURE_NAMES


# ------------------ Configuration ------------------

DATA_PATH = "data/processed/api_logs.json"
MODEL_PATH = "models/trained/xgboost.pkl"
METADATA_PATH = "models/metadata/xgboost.json"

RANDOM_STATE = 42
TEST_SIZE = 0.25


# ------------------ Load Dataset ------------------

with open(DATA_PATH, "r") as f:
    dataset = json.load(f)

X = np.array([row["features"] for row in dataset])
y = np.array([row["label"] for row in dataset])

attack_rate = float(y.mean())


# ------------------ Train / Test Split ------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)


# ------------------ Model ------------------

model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# ------------------ Cross-Validation (Training Only) ------------------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)


# ------------------ Fit Model ------------------

model.fit(X_train, y_train)


# ------------------ Evaluation ------------------

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
    "cv_roc_auc_mean": float(cv_scores.mean()),
    "cv_roc_auc_std": float(cv_scores.std())
}


# ------------------ Save Model ------------------

joblib.dump(model, MODEL_PATH)


# ------------------ Save Metadata ------------------

metadata = {
    "model": "XGBoostClassifier",
    "trained_at": datetime.utcnow().isoformat(),
    "features": FEATURE_NAMES,
    "n_features": len(FEATURE_NAMES),
    "test_size": TEST_SIZE,
    "attack_rate": attack_rate,
    "metrics": metrics
}

with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=2)


# ------------------ Output ------------------

print("[+] XGBoost training complete")
print("[+] Test ROC-AUC:", round(metrics["roc_auc"], 4))
print("[+] CV ROC-AUC:", round(metrics["cv_roc_auc_mean"], 4))

