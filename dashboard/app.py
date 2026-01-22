from flask import Flask, render_template, request, redirect, url_for
from dashboard.services.model_loader import load_models
from dashboard.services.predictor import predict_request, predict_batch
import json
import pandas as pd
from data.generate_synthetic_logs import generate_request

app = Flask(__name__)
models = load_models()


@app.route("/", methods=["GET"])
def home():
    return render_template("dashboard.html")


@app.route("/analyze", methods=["POST"])
def analyze_single():
    try:
        input_json = request.form.get("log", "")
        api_request = json.loads(input_json)
        results = predict_request(models, api_request)
        return render_template(
            "dashboard.html",
            results=results,
            input_json=input_json
        )
    except Exception as e:
        return render_template(
            "dashboard.html",
            results={"error": str(e)},
            input_json=input_json
        )


@app.route("/batch", methods=["POST"])
def analyze_batch():
    try:
        file = request.files["csv_file"]
        df = pd.read_csv(file)
        batch_results = predict_batch(models, df)
        return render_template(
            "dashboard.html",
            batch_results=batch_results
        )
    except Exception as e:
        return render_template(
            "dashboard.html",
            results={"error": str(e)}
        )


@app.route("/generate", methods=["GET"])
def generate_random():
    log = generate_request(malicious=False)
    return render_template(
        "dashboard.html",
        input_json=json.dumps(log, indent=2)
    )


if __name__ == "__main__":
    app.run(debug=True)

