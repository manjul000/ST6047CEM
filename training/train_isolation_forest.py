"""
Isolation Forest training for unsupervised API abuse detection.
"""

import json
import joblib
import numpy as np
from datetime import datetime

from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from features.feature_definitions import FEATURE_NAMES


# ------------------ Configuration ------------------

DATA_PATH = "data/processed/api_logs.json"
MODEL_PATH = "models/trained/isolation_forest.pkl"
METADATA_PATH = "models/metadata/isolation_forest.json"

RANDOM_STATE = 42
CONTAMINATION = 0.1  # estimated anomaly rate


# ------------------ Load Dataset ------------------

with open(DATA_PATH, "r") as f:
    dataset = json.load(f)

X = np.array([row["features"] for row in dataset])
y = np.array([row["label"] for row in dataset])


# ------------------ Model ------------------

model = IsolationForest(
    n_estimators=300,
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# ------------------ Fit (Unsupervised) ------------------

model.fit(X)


# ------------------ Anomaly Scoring ------------------

# Higher score => more anomalous
scores = -model.decision_function(X)

roc_auc = roc_auc_score(y, scores)


# ------------------ Save Model ------------------

joblib.dump(model, MODEL_PATH)


# ------------------ Save Metadata ------------------

metadata = {
    "model": "IsolationForest",
    "trained_at": datetime.utcnow().isoformat(),
    "features": FEATURE_NAMES,
    "n_features": len(FEATURE_NAMES),
    "contamination": CONTAMINATION,
    "roc_auc_against_labels": float(roc_auc)
}

with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=2)


# ------------------ Output ------------------

print("[+] Isolation Forest training complete")
print("[+] ROC-AUC vs labels:", round(roc_auc, 4))

