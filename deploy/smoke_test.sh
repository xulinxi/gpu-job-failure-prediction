#!/usr/bin/env bash
# Call a running instance of the service and check the answers: every call must return
# HTTP 200, every prediction must contain a probability, the two examples with a clear
# history must be flagged / not flagged, the explanation must list the features and the page
# for people must be served.
# Usage: ./deploy/smoke_test.sh [base-url]        (default: http://localhost:9696)
set -euo pipefail
URL="${1:-http://localhost:9696}"
URL="${URL%/}"

echo "GET $URL/health"
for attempt in 1 2 3 4 5 6; do   # a service that was just started can need a few seconds
  if curl --silent --fail --max-time 30 "$URL/health"; then echo; break; fi
  if [ "$attempt" -eq 6 ]; then
    curl --silent --show-error --fail --max-time 30 "$URL/health" || true   # show the reason
    echo "health check failed" >&2
    exit 1
  fi
  echo "  no answer yet, trying again in 5 seconds"
  sleep 5
done

predict() {  # $1 = description, $2 = JSON body, $3 = expected value of "flagged" (optional)
  local body
  echo
  echo "POST $URL/predict   ($1)"
  body="$(curl --silent --show-error --fail --max-time 30 -X POST "$URL/predict" \
    -H "Content-Type: application/json" -d "$2")"
  echo "$body"
  case "$body" in
    *'"failure_probability"'*) ;;
    *) echo "unexpected answer: no failure_probability" >&2; exit 1 ;;
  esac
  if [ -n "${3:-}" ]; then
    case "$body" in
      *"\"flagged\":$3"*|*"\"flagged\": $3"*) ;;
      *) echo "unexpected answer: expected flagged = $3" >&2; exit 1 ;;
    esac
  fi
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
                "group_hours_since_known": 0.2}}' \
  true

predict "job group that has been succeeding" \
  '{"user": "team-b", "group": "hourly-eval",
    "tasks": [{"role": "PyTorchWorker", "instances": 4, "cpu_cores": 8, "memory_gb": 40, "gpus": 1}],
    "workload": "bert",
    "history": {"user_sub_1h": 0, "user_sub_1d": 30, "user_sub_7d": 200, "user_known_1d": 30,
                "user_fail_rate_1d": 0.03, "user_known_7d": 200, "user_fail_rate_7d": 0.03,
                "user_last_failed": 0, "user_hours_since_known": 0.5, "group_sub_7d": 150,
                "group_known_7d": 150, "group_fail_rate_7d": 0.01, "group_last_failed": 0,
                "group_hours_since_known": 0.5}}' \
  false

echo
echo "POST $URL/explain   (new user: the same probability, split by feature)"
explained="$(curl --silent --show-error --fail --max-time 30 -X POST "$URL/explain" -H "Content-Type: application/json" \
  -d '{"user": "a-new-user", "tasks": [{"role": "worker", "instances": 1, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 0.5}]}')"
case "$explained" in
  *'"contributions"'*'"feature"'*) echo "ok: $(printf '%s' "$explained" | grep -o '"feature"' | wc -l | tr -d ' ') features explained" ;;
  *) echo "unexpected answer: no contributions" >&2; exit 1 ;;
esac

echo
echo "GET $URL/ui   (page for people)"
page="$(curl --silent --show-error --fail --max-time 30 "$URL/ui")"
case "$page" in
  *'<title>ComputeGuard Predict</title>'*) echo "ok: the page is served" ;;
  *) echo "unexpected answer: not the page" >&2; exit 1 ;;
esac

echo
echo "smoke test passed"
