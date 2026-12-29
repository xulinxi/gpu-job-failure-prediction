#!/usr/bin/env bash
# Delete everything deploy.sh created. Usage: ./deploy/teardown.sh [--yes]
# Exit code 1 and a FAILED line for everything that could not be deleted.
set -uo pipefail

APP_NAME="${APP_NAME:-computeguard-predict}"
# Region: AWS_REGION, else AWS_DEFAULT_REGION, else the Region of the AWS CLI profile, else us-east-1.
export AWS_REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region 2>/dev/null || true)}}"
export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""
ROLE_NAME="$APP_NAME-lambda"
DEPLOY_ROLE_NAME="$APP_NAME-github-deploy"
LOG_GROUP="/aws/lambda/$APP_NAME"
TABLE_NAME="$APP_NAME-requests"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)" || exit 1
echo "This deletes in account $ACCOUNT_ID, region $AWS_REGION:"
echo "  Lambda function and its URL: $APP_NAME"
echo "  ECR repository and all images: $APP_NAME"
echo "  IAM roles: $ROLE_NAME and, if deploy/github_deploy_role.sh was used, $DEPLOY_ROLE_NAME"
echo "  DynamoDB table with the request log: $TABLE_NAME"
echo "  Log group: $LOG_GROUP"
echo "  CloudWatch dashboard and alarms, and the alert topic, if deploy/monitoring.sh was used"
if [ "${1:-}" != "--yes" ]; then
  read -r -p "Type the name '$APP_NAME' to continue: " answer
  [ "$answer" = "$APP_NAME" ] || { echo "cancelled"; exit 1; }
fi

failed=0
missing=0
run() {  # "not found" means there is nothing to delete; any other error is reported
  echo "+ $*"
  local out
  if out="$("$@" 2>&1)"; then return 0; fi
  case "$out" in
    *ResourceNotFound*|*NoSuchEntity*|*RepositoryNotFoundException*|*DashboardNotFoundError*)
      echo "  (nothing to delete)"; missing=$((missing + 1)) ;;
    *) echo "  FAILED: $out" >&2; failed=1 ;;
  esac
}
run aws lambda delete-function-url-config --function-name "$APP_NAME"
run aws lambda delete-function --function-name "$APP_NAME"
run aws logs delete-log-group --log-group-name "$LOG_GROUP"
run aws ecr delete-repository --repository-name "$APP_NAME" --force
missing_in_region=$missing   # the four calls above look in $AWS_REGION only; IAM (below) is global
run aws cloudwatch delete-alarms --alarm-names "$APP_NAME-server-errors" "$APP_NAME-slow-answers" "$APP_NAME-throttled"
run aws cloudwatch delete-dashboards --dashboard-names "$APP_NAME"
run aws sns delete-topic --topic-arn "arn:aws:sns:$AWS_REGION:$ACCOUNT_ID:$APP_NAME-alerts"
run aws dynamodb delete-table --table-name "$TABLE_NAME" --query TableDescription.TableStatus --output text
run aws iam delete-role-policy --role-name "$ROLE_NAME" --policy-name request-log
run aws iam delete-role-policy --role-name "$DEPLOY_ROLE_NAME" --policy-name deploy
run aws iam delete-role --role-name "$DEPLOY_ROLE_NAME"
run aws iam detach-role-policy --role-name "$ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
run aws iam delete-role --role-name "$ROLE_NAME"
if [ "$missing_in_region" -eq 4 ]; then
  echo "NOTE: no function, URL, log group or ECR repository of '$APP_NAME' exists in"
  echo "      account $ACCOUNT_ID, region $AWS_REGION."
  echo "      If deploy.sh ran with another Region, profile or APP_NAME, they still exist there:"
  echo "      run this script again with the same settings, for example AWS_REGION=<that region> $0"
fi
if [ "$failed" -ne 0 ]; then
  echo "NOT everything was deleted: see the FAILED lines above" >&2
  exit 1
fi
echo "done"
