import json
import csv
import random
from datetime import datetime
from data.generate_synthetic_logs import generate_request

SCENARIOS = {
    "normal": 0.0,
    "credential_stuffing": 0.7,
    "mixed": 0.3,
    "high_risk": 0.9
}

COUNT = 50


def main():
    all_logs = []
    for scenario, ratio in SCENARIOS.items():
        for _ in range(COUNT):
            malicious = random.random() < ratio
            log = generate_request(malicious=malicious)
            log["scenario"] = scenario
            log["generated_at"] = datetime.utcnow().isoformat()
            all_logs.append(log)

    # JSON output
    with open("data/processed/scenario_logs.json", "w") as f:
        json.dump(all_logs, f, indent=2)

    # CSV output (dashboard-compatible)
    with open("data/processed/scenario_logs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method",
            "endpoint",
            "status_code",
            "response_time",
            "timestamp",
            "ip_address"
        ])

        for log in all_logs:
            writer.writerow([
                log["method"],
                log["endpoint"],
                log["status_code"],
                log["response_time"],
                log["timestamp"],
                log["ip_address"]
            ])

    print("[+] Generated scenario_logs.json and scenario_logs.csv")


if __name__ == "__main__":
    main()

