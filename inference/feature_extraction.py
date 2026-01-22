"""
Feature extraction logic for API request logs.

This module converts raw API request attributes into a fixed-length
numerical feature vector compatible with trained ML models.
"""

from features.feature_definitions import FEATURE_NAMES
import ipaddress


SENSITIVE_KEYWORDS = {
    "admin",
    "login",
    "auth",
    "password",
    "token",
    "secret",
    "config",
    "system"
}


def is_private_ip(ip: str) -> int:
    try:
        return int(ipaddress.ip_address(ip).is_private)
    except Exception:
        return 0


def extract_features(request: dict) -> list:
    """
    Extract ordered feature vector from a single API request.

    Parameters:
        request (dict): {
            method, endpoint, status_code,
            response_time, timestamp, ip_address
        }

    Returns:
        list: Feature vector aligned with FEATURE_NAMES
    """

    features = {}

    # ---------- HTTP Method ----------
    method = str(request.get("method", "")).upper()
    features["is_GET"] = int(method == "GET")
    features["is_POST"] = int(method == "POST")
    features["is_PUT"] = int(method == "PUT")
    features["is_DELETE"] = int(method == "DELETE")

    # ---------- Status Code ----------
    try:
        status = int(float(request.get("status_code", 200)))
    except Exception:
        status = 200

    features["status_code"] = float(status)
    features["is_2xx"] = int(200 <= status < 300)
    features["is_4xx"] = int(400 <= status < 500)
    features["is_5xx"] = int(500 <= status < 600)

    # ---------- Response Time ----------
    try:
        rt = float(request.get("response_time", 0.0))
    except Exception:
        rt = 0.0

    features["response_time"] = rt
    features["is_fast"] = int(rt < 0.5)
    features["is_slow"] = int(rt > 2.0)
    features["is_very_slow"] = int(rt > 5.0)

    # ---------- Endpoint Structure ----------
    endpoint = str(request.get("endpoint", ""))
    features["endpoint_length"] = len(endpoint)
    features["endpoint_depth"] = endpoint.count("/")
    features["has_query_params"] = int("?" in endpoint)
    features["has_ids"] = int(any(char.isdigit() for char in endpoint))

    # ---------- Sensitive Endpoint ----------
    endpoint_lower = endpoint.lower()
    features["is_sensitive_endpoint"] = int(
        any(keyword in endpoint_lower for keyword in SENSITIVE_KEYWORDS)
    )

    # ---------- Temporal Features ----------
    timestamp = str(request.get("timestamp", ""))
    try:
        if "T" in timestamp:
            hour = int(timestamp.split("T")[1].split(":")[0])
        else:
            hour = 12
    except Exception:
        hour = 12

    features["hour_of_day"] = float(hour)
    features["is_business_hours"] = int(9 <= hour <= 17)

    # ---------- IP Address ----------
    ip = str(request.get("ip_address", ""))
    features["ip_private"] = is_private_ip(ip)

    # ---------- Ordered Vector ----------
    return [features.get(name, 0.0) for name in FEATURE_NAMES]

