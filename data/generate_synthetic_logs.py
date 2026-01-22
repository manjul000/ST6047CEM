"""
Synthetic API log generator for API abuse detection.

This script generates labeled API request logs that simulate
normal behavior and multiple categories of malicious activity.

Labels are assigned based on explicit security rules.
"""

import random
import json
from datetime import datetime, timedelta
from inference.feature_extraction import extract_features
from features.feature_definitions import FEATURE_NAMES

random.seed(42)

HTTP_METHODS = ["GET", "POST", "PUT", "DELETE"]

NORMAL_ENDPOINTS = [
    "/api/user/profile",
    "/api/user/balance",
    "/api/transactions",
    "/api/transactions/history"
]

SENSITIVE_ENDPOINTS = [
    "/api/admin/login",
    "/api/admin/config",
    "/api/auth/token",
    "/api/user/password"
]

ALL_ENDPOINTS = NORMAL_ENDPOINTS + SENSITIVE_ENDPOINTS

PUBLIC_IPS = ["8.8.8.8", "1.1.1.1", "52.95.110.1"]
PRIVATE_IPS = ["10.0.0.5", "192.168.1.10", "172.16.0.3"]


def random_timestamp():
    base = datetime.now()
    delta = timedelta(minutes=random.randint(0, 1440))
    return (base - delta).isoformat()


def generate_request(malicious=False):
    request = {}

    request["method"] = random.choice(HTTP_METHODS)

    # Endpoint selection with overlap
    if malicious:
        request["endpoint"] = random.choice(
            SENSITIVE_ENDPOINTS if random.random() < 0.6 else NORMAL_ENDPOINTS
        )
    else:
        request["endpoint"] = random.choice(
            NORMAL_ENDPOINTS if random.random() < 0.85 else SENSITIVE_ENDPOINTS
        )

    # Status codes with ambiguity
    if malicious:
        request["status_code"] = random.choices(
            [200, 401, 403, 404, 500],
            weights=[0.15, 0.3, 0.25, 0.2, 0.1]
        )[0]
        request["response_time"] = round(random.uniform(0.2, 6.5), 2)
        request["ip_address"] = random.choice(PUBLIC_IPS + PRIVATE_IPS)
    else:
        request["status_code"] = random.choices(
            [200, 201, 204, 400, 401],
            weights=[0.75, 0.1, 0.05, 0.05, 0.05]
        )[0]
        request["response_time"] = round(random.uniform(0.1, 3.0), 2)
        request["ip_address"] = random.choice(PRIVATE_IPS + PUBLIC_IPS)

    request["timestamp"] = random_timestamp()
    return request


def label_request(request):
    reasons = []

    endpoint = request["endpoint"]
    status = request["status_code"]
    rt = request["response_time"]
    method = request["method"]

    # Unauthorized access attempts (but not all are attacks)
    if status in [401, 403] and "admin" in endpoint:
        if random.random() < 0.85:  # some failed logins are legitimate
            reasons.append("unauthorized_sensitive_access")

    # Resource exhaustion (rare but strong signal)
    if rt > 6.0 and random.random() < 0.9:
        reasons.append("resource_exhaustion")

    # Destructive failures
    if method == "DELETE" and status >= 400:
        if random.random() < 0.8:
            reasons.append("failed_destructive_action")

    # Legitimate operational failures (false positives)
    if status >= 500 and random.random() < 0.4:
        reasons = []

    label = int(len(reasons) > 0)
    return label, reasons

def generate_dataset(n_samples=10000, attack_ratio=0.2):
    data = []

    for _ in range(n_samples):
        is_attack = random.random() < attack_ratio
        req = generate_request(malicious=is_attack)
        label, reasons = label_request(req)

        features = extract_features(req)

        data.append({
            "request": req,
            "features": features,
            "label": label,
            "attack_reasons": reasons
        })

    return data


def main():
    dataset = generate_dataset()
    output_path = "data/processed/api_logs.json"

    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"[+] Generated {len(dataset)} API logs")
    print(f"[+] Saved to {output_path}")
    print(f"[+] Features per sample: {len(FEATURE_NAMES)}")


if __name__ == "__main__":
    main()

