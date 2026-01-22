from inference.feature_extraction import extract_features
import numpy as np
import pandas as pd


def predict_batch(models, df):
    results = {}

    required_cols = {
        "method", "endpoint", "status_code",
        "response_time", "timestamp", "ip_address"
    }

    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"CSV missing required columns: {required_cols - set(df.columns)}"
        )

    for model_name, model in models.items():

        # -------------------------
        # Isolation Forest (unsupervised)
        # -------------------------
        if model_name == "IsolationForest":
            scores = []

            for _, row in df.iterrows():
                clean_row = {
                    "method": str(row["method"]).upper(),
                    "endpoint": str(row["endpoint"]),
                    "status_code": int(row["status_code"]),
                    "response_time": float(row["response_time"]),
                    "timestamp": str(row["timestamp"]),
                    "ip_address": str(row["ip_address"])
                }

                features = extract_features(clean_row)
                score = -model.decision_function([features])[0]
                scores.append(score)

            avg_score = sum(scores) / len(scores)

            results[model_name] = {
                "avg_anomaly_score": round(float(avg_score), 4),
                "max_anomaly_score": round(float(max(scores)), 4),
                "risk_level": (
                    "High" if avg_score >= 0.15 else
                    "Medium" if avg_score >= 0.05 else
                    "Low"
                ),
                "decision": (
                    "Anomalous Traffic" if avg_score >= 0.1
                    else "Normal Traffic"
                )
            }

        # -------------------------
        # Supervised models
        # -------------------------
        else:
            probs = []

            for _, row in df.iterrows():
                clean_row = {
                    "method": str(row["method"]).upper(),
                    "endpoint": str(row["endpoint"]),
                    "status_code": int(row["status_code"]),
                    "response_time": float(row["response_time"]),
                    "timestamp": str(row["timestamp"]),
                    "ip_address": str(row["ip_address"])
                }

                features = extract_features(clean_row)
                prob = model.predict_proba([features])[0][1]
                probs.append(prob)

            avg_prob = sum(probs) / len(probs)

            results[model_name] = {
                "avg_probability": round(float(avg_prob), 4),
                "malicious_ratio": round(
                    sum(p >= 0.5 for p in probs) / len(probs), 4
                ),
                "risk_level": (
                    "High" if avg_prob >= 0.75 else
                    "Medium" if avg_prob >= 0.4 else
                    "Low"
                ),
                "decision": (
                    "Malicious Traffic" if avg_prob >= 0.5
                    else "Normal Traffic"
                )
            }

    return results


def predict_request(models, request):
    features = extract_features(request)
    X = np.array(features).reshape(1, -1)

    results = {}

    for name, model in models.items():
        if name == "IsolationForest":
            score = -model.decision_function(X)[0]
            results[name] = {
                "anomaly_score": round(float(score), 4)
            }
        else:
            prob = model.predict_proba(X)[0][1]
            pred = int(prob >= 0.5)

            results[name] = {
                "probability": round(float(prob), 4),
                "prediction": pred,
                "risk_level": (
                    "High" if prob >= 0.75 else
                    "Medium" if prob >= 0.4 else
                    "Low"
                )
            }

    return results

