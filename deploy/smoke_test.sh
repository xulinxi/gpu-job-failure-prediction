#!/usr/bin/env bash
# Call a running instance of the service and check the answers.
# Usage: ./deploy/smoke_test.sh [base-url]        (default: http://localhost:9696)
set -euo pipefail
URL="${1:-http://localhost:9696}"
URL="${URL%/}"

echo "GET $URL/health"
for attempt in 1 2 3 4 5 6; do   # the first call to a new deployment can take a few seconds
  if curl --silent --show-error --fail --max-time 30 "$URL/health"; then echo; break; fi
  [ "$attempt" -lt 6 ] || { echo "health check failed" >&2; exit 1; }
  sleep 5
done

predict() {  # $1 = description, $2 = JSON body
  echo
  echo "POST $URL/predict   ($1)"
  curl --silent --show-error --fail --max-time 30 -X POST "$URL/predict" \
    -H "Content-Type: application/json" -d "$2"
  echo
}

predict "new user, nothing known" \
  '{"user": "a-new-user", "tasks": [{"role": "worker", "instances": 1, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 0.5}]}'

predict "job group whose recent runs failed" \
  '{"user": "team-a", "group": "nightly-training",
    "tasks": [{"role": "ps", "instances": 2, "cpu_cores": 6, "memory_gb": 19.5, "gpus": 0},
              {"role": "worker", "instances": 8, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 1}],
    "history": {"user_sub_1h": 3, "user_sub_1d": 12, "user_sub_7d": 40, "user_known_1d": 9,
                "user_fail_rate_1d": 0.7, "user_known_7d": 35, "user_fail_rate_7d": 0.45,
                "user_last_failed": 1, "user_hours_since_known": 0.2, "group_sub_7d": 10,
                "group_known_7d": 8, "group_fail_rate_7d": 0.8, "group_last_failed": 1,
                "group_hours_since_known": 0.2}}'

predict "job group that has been succeeding" \
  '{"user": "team-b", "group": "hourly-eval",
    "tasks": [{"role": "PyTorchWorker", "instances": 4, "cpu_cores": 8, "memory_gb": 40, "gpus": 1}],
    "workload": "bert",
    "history": {"user_sub_1d": 30, "user_sub_7d": 200, "user_known_1d": 30, "user_fail_rate_1d": 0.03,
                "user_known_7d": 200, "user_fail_rate_7d": 0.03, "user_last_failed": 0,
                "user_hours_since_known": 0.5, "group_sub_7d": 150, "group_known_7d": 150,
                "group_fail_rate_7d": 0.01, "group_last_failed": 0, "group_hours_since_known": 0.5}}'

echo
echo "smoke test passed"
