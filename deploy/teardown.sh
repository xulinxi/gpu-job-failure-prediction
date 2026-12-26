#!/usr/bin/env bash
# Delete everything deploy.sh created. Usage: ./deploy/teardown.sh [--yes]
set -uo pipefail

APP_NAME="${APP_NAME:-computeguard-predict}"
export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""
ROLE_NAME="$APP_NAME-lambda"
LOG_GROUP="/aws/lambda/$APP_NAME"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)" || exit 1
echo "This deletes in account $ACCOUNT_ID, region $AWS_REGION:"
echo "  Lambda function and its URL: $APP_NAME"
echo "  ECR repository and all images: $APP_NAME"
echo "  IAM role: $ROLE_NAME"
echo "  Log group: $LOG_GROUP"
if [ "${1:-}" != "--yes" ]; then
  read -r -p "Type the name '$APP_NAME' to continue: " answer
  [ "$answer" = "$APP_NAME" ] || { echo "cancelled"; exit 1; }
fi

run() { echo "+ $*"; "$@" >/dev/null 2>&1 || echo "  (nothing to delete)"; }
run aws lambda delete-function-url-config --function-name "$APP_NAME"
run aws lambda delete-function --function-name "$APP_NAME"
run aws logs delete-log-group --log-group-name "$LOG_GROUP"
run aws iam detach-role-policy --role-name "$ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
run aws iam delete-role --role-name "$ROLE_NAME"
run aws ecr delete-repository --repository-name "$APP_NAME" --force
echo "done"
