"""
Canonical feature definitions for API abuse detection.

This file is the single source of truth for:
- Feature names
- Feature ordering
- Feature semantics

Any change here must be reflected across training and inference.
"""

FEATURE_NAMES = [
    # HTTP method (one-hot)
    "is_GET",
    "is_POST",
    "is_PUT",
    "is_DELETE",

    # Status code
    "status_code",
    "is_2xx",
    "is_4xx",
    "is_5xx",

    # Response time behavior
    "response_time",
    "is_fast",
    "is_slow",
    "is_very_slow",

    # Endpoint structure
    "endpoint_length",
    "endpoint_depth",
    "has_query_params",
    "has_ids",

    # Security semantics
    "is_sensitive_endpoint",

    # Temporal behavior
    "hour_of_day",
    "is_business_hours",

    # Network behavior
    "ip_private"
]

