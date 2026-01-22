import joblib

MODEL_PATHS = {
    "RandomForest": "models/trained/randomforest.pkl",
    "XGBoost": "models/trained/xgboost.pkl",
    "IsolationForest": "models/trained/isolation_forest.pkl"
}


def load_models():
    models = {}
    for name, path in MODEL_PATHS.items():
        models[name] = joblib.load(path)
    return models

