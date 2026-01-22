"""
Unified model evaluation and comparison.
"""

import json
import pandas as pd

MODEL_METADATA_FILES = [
    "models/metadata/randomforest.json",
    "models/metadata/xgboost.json",
    "models/metadata/isolation_forest.json"
]


def load_metadata():
    records = []
    for path in MODEL_METADATA_FILES:
        with open(path, "r") as f:
            data = json.load(f)

        record = {
            "model": data["model"]
        }

        if "metrics" in data:
            record.update(data["metrics"])
        else:
            record["roc_auc"] = data["roc_auc_against_labels"]

        records.append(record)

    return pd.DataFrame(records)


def main():
    df = load_metadata()
    df = df.round(4)

    print("\nModel Comparison:\n")
    print(df.to_string(index=False))

    df.to_csv("evaluation/model_comparison.csv", index=False)
    print("\n[+] Saved to evaluation/model_comparison.csv")


if __name__ == "__main__":
    main()

