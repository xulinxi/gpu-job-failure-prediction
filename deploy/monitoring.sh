#!/usr/bin/env bash
# Dashboard and alarms for the live service, from metrics AWS records anyway.
#
#   ./deploy/monitoring.sh                      # dashboard + three alarms
#   ALERT_EMAIL=you@example.com ./deploy/monitoring.sh   # also send alarms by email (confirm the mail AWS sends)
#   ./deploy/monitoring.sh test                 # set the error alarm to ALARM for a moment, to prove the alert path
#
# Nothing in the function or its image changes. A Lambda function URL reports, per request,
# UrlRequestCount, Url4xxCount, Url5xxCount and UrlRequestLatency (namespace AWS/Lambda). The
# plain Lambda metric "Errors" would not do: when the app answers HTTP 500 the invocation itself
# succeeded, so "Errors" stays 0. Url5xxCount counts what the caller saw.
#
# Cost: within the always-free allowance of CloudWatch (3 dashboards, 10 alarms) and SNS
# (1,000 emails a month). teardown.sh removes all of it.
set -euo pipefail

APP_NAME="${APP_NAME:-computeguard-predict}"
export AWS_REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region 2>/dev/null || true)}}"
export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""
TABLE_NAME="$APP_NAME-requests"
TOPIC_NAME="$APP_NAME-alerts"
ERRORS_ALARM="$APP_NAME-server-errors"
LATENCY_ALARM="$APP_NAME-slow-answers"
THROTTLE_ALARM="$APP_NAME-throttled"
# Thresholds. A cold start takes 5 to 7 seconds and happens after every idle period, so the
# latency alarm watches the MEDIAN over 15 minutes, which one cold start cannot move.
ERRORS_IN_5_MIN="${ERRORS_IN_5_MIN:-3}"
MEDIAN_LATENCY_MS="${MEDIAN_LATENCY_MS:-2000}"

if [ "${1:-}" = "test" ]; then
  aws cloudwatch set-alarm-state --alarm-name "$ERRORS_ALARM" --state-value ALARM \
    --state-reason "Manual test of the alert path by deploy/monitoring.sh test"
  echo "set $ERRORS_ALARM to ALARM; CloudWatch returns it to OK at the next evaluation"
  aws cloudwatch describe-alarm-history --alarm-name "$ERRORS_ALARM" --history-item-type StateUpdate \
    --max-items 2 --query 'AlarmHistoryItems[].HistorySummary' --output text
  exit 0
fi

ACTIONS=()
if [ -n "${ALERT_EMAIL:-}" ]; then
  TOPIC_ARN="$(aws sns create-topic --name "$TOPIC_NAME" --query TopicArn --output text)"
  aws sns subscribe --topic-arn "$TOPIC_ARN" --protocol email --notification-endpoint "$ALERT_EMAIL" >/dev/null
  ACTIONS=(--alarm-actions "$TOPIC_ARN" --ok-actions "$TOPIC_ARN")
  echo "alerts go to the address in ALERT_EMAIL once the confirmation mail from AWS is confirmed"
else
  TOPIC_ARN="$(aws sns list-topics --query "Topics[?ends_with(TopicArn, ':$TOPIC_NAME')].TopicArn | [0]" --output text)"
  if [ "$TOPIC_ARN" != "None" ] && [ -n "$TOPIC_ARN" ]; then ACTIONS=(--alarm-actions "$TOPIC_ARN" --ok-actions "$TOPIC_ARN"); fi
fi

DIM="Name=FunctionName,Value=$APP_NAME"
# Missing data means "nobody called the service", which is the normal state here: not an alarm.
aws cloudwatch put-metric-alarm --alarm-name "$ERRORS_ALARM" \
  --alarm-description "The service answered HTTP 5xx at least $ERRORS_IN_5_MIN times in 5 minutes" \
  --namespace AWS/Lambda --metric-name Url5xxCount --dimensions "$DIM" --statistic Sum --period 300 \
  --evaluation-periods 1 --threshold "$ERRORS_IN_5_MIN" --comparison-operator GreaterThanOrEqualToThreshold \
  --treat-missing-data notBreaching ${ACTIONS[@]+"${ACTIONS[@]}"}
aws cloudwatch put-metric-alarm --alarm-name "$LATENCY_ALARM" \
  --alarm-description "Median answer time above $MEDIAN_LATENCY_MS ms in 3 periods of 5 minutes in a row" \
  --namespace AWS/Lambda --metric-name UrlRequestLatency --dimensions "$DIM" --extended-statistic p50 --period 300 \
  --evaluation-periods 3 --datapoints-to-alarm 3 --threshold "$MEDIAN_LATENCY_MS" \
  --comparison-operator GreaterThanThreshold --treat-missing-data notBreaching \
  --evaluate-low-sample-count-percentile ignore ${ACTIONS[@]+"${ACTIONS[@]}"}
aws cloudwatch put-metric-alarm --alarm-name "$THROTTLE_ALARM" \
  --alarm-description "Requests were rejected because the concurrency limit was reached" \
  --namespace AWS/Lambda --metric-name Throttles --dimensions "$DIM" --statistic Sum --period 300 \
  --evaluation-periods 1 --threshold 1 --comparison-operator GreaterThanOrEqualToThreshold \
  --treat-missing-data notBreaching ${ACTIONS[@]+"${ACTIONS[@]}"}

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
alarm_arn() { printf 'arn:aws:cloudwatch:%s:%s:alarm:%s' "$AWS_REGION" "$ACCOUNT_ID" "$1"; }
BODY="$(cat <<JSON
{"widgets": [
 {"type": "alarm", "x": 0, "y": 0, "width": 24, "height": 2, "properties": {"title": "Alarms",
   "alarms": ["$(alarm_arn "$ERRORS_ALARM")", "$(alarm_arn "$LATENCY_ALARM")", "$(alarm_arn "$THROTTLE_ALARM")"]}},
 {"type": "metric", "x": 0, "y": 2, "width": 12, "height": 6, "properties": {"title": "Requests and errors (per 5 minutes)",
   "region": "$AWS_REGION", "stat": "Sum", "period": 300, "view": "timeSeries", "metrics": [
     ["AWS/Lambda", "UrlRequestCount", "FunctionName", "$APP_NAME", {"label": "requests"}],
     [".", "Url4xxCount", ".", ".", {"label": "4xx (caller's mistake)"}],
     [".", "Url5xxCount", ".", ".", {"label": "5xx (our mistake)"}]]}},
 {"type": "metric", "x": 12, "y": 2, "width": 12, "height": 6, "properties": {"title": "Error rate (5xx / requests, %)",
   "region": "$AWS_REGION", "period": 300, "view": "timeSeries", "yAxis": {"left": {"min": 0}}, "metrics": [
     [{"expression": "100 * errors / requests", "label": "5xx rate", "id": "rate"}],
     ["AWS/Lambda", "Url5xxCount", "FunctionName", "$APP_NAME", {"id": "errors", "stat": "Sum", "visible": false}],
     [".", "UrlRequestCount", ".", ".", {"id": "requests", "stat": "Sum", "visible": false}]]}},
 {"type": "metric", "x": 0, "y": 8, "width": 12, "height": 6, "properties": {"title": "Answer time seen by the caller (ms)",
   "region": "$AWS_REGION", "period": 300, "view": "timeSeries", "metrics": [
     ["AWS/Lambda", "UrlRequestLatency", "FunctionName", "$APP_NAME", {"stat": "p50", "label": "median"}],
     ["...", {"stat": "p95", "label": "p95"}],
     ["...", {"stat": "Maximum", "label": "slowest (cold starts)"}]],
   "annotations": {"horizontal": [{"label": "alarm on the median", "value": $MEDIAN_LATENCY_MS}]}}},
 {"type": "metric", "x": 12, "y": 8, "width": 12, "height": 6, "properties": {"title": "Inside the function",
   "region": "$AWS_REGION", "period": 300, "view": "timeSeries", "metrics": [
     ["AWS/Lambda", "Duration", "FunctionName", "$APP_NAME", {"stat": "p50", "label": "run time, median (ms)"}],
     ["...", {"stat": "Maximum", "label": "run time, slowest (ms)"}],
     [".", "ConcurrentExecutions", ".", ".", {"stat": "Maximum", "label": "instances in use", "yAxis": "right"}],
     [".", "Throttles", ".", ".", {"stat": "Sum", "label": "throttled", "yAxis": "right"}]]}},
 {"type": "metric", "x": 0, "y": 14, "width": 12, "height": 6, "properties": {"title": "Request log (DynamoDB)",
   "region": "$AWS_REGION", "period": 300, "stat": "Sum", "view": "timeSeries", "metrics": [
     ["AWS/DynamoDB", "ConsumedWriteCapacityUnits", "TableName", "$TABLE_NAME", {"label": "write units used"}],
     [".", "WriteThrottleEvents", ".", ".", {"label": "writes rejected"}]]}},
 {"type": "text", "x": 12, "y": 14, "width": 12, "height": 6, "properties": {"markdown":
   "### What is and is not watched\\n* **Watched:** is the service up, how fast, how often it fails, is the log being written.\\n* **Not watched here:** whether the predictions are right. Nobody reports back whether a job failed. The repository covers that offline: drift report, label-free estimate, weekly replay.\\n* Created by deploy/monitoring.sh, removed by deploy/teardown.sh."}}
]}
JSON
)"
aws cloudwatch put-dashboard --dashboard-name "$APP_NAME" --dashboard-body "$BODY" --query DashboardValidationMessages --output text
echo "dashboard: https://$AWS_REGION.console.aws.amazon.com/cloudwatch/home?region=$AWS_REGION#dashboards/dashboard/$APP_NAME"
aws cloudwatch describe-alarms --alarm-name-prefix "$APP_NAME-" --query 'MetricAlarms[].[AlarmName,StateValue]' --output text
