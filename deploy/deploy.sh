#!/usr/bin/env bash
# Deploy the prediction service to AWS Lambda (container image) behind a public Function URL.
#
# Prerequisites
#   * Docker
#   * AWS CLI v2, version 2.32 or newer, with working credentials (for example `aws login`)
#   * model/model.bin exists (it is committed; `python train.py` rebuilds it)
#
# Usage (from the repository root)
#   ./deploy/deploy.sh          create everything, or update the function to a new image
#   ./deploy/teardown.sh        delete everything again
#
# What it creates (names, sizes and the Region can be overridden with environment variables)
#   * ECR repository         $APP_NAME               private, keeps the two newest images
#   * IAM role               $APP_NAME-lambda        may write logs and use the one table below
#   * DynamoDB table         $APP_NAME-requests      request log, 2 read and 2 write units
#                                                    (REQUEST_LOG=off skips it)
#   * CloudWatch log group   /aws/lambda/$APP_NAME   14 days retention
#   * Lambda function        $APP_NAME               container image, 1024 MB, 30 s timeout
#   * Function URL           public, no authentication (anyone with the URL can call it)
#
# The script can be run again at any time: existing resources are reused.
set -euo pipefail

APP_NAME="${APP_NAME:-computeguard-predict}"
# Region: AWS_REGION, else AWS_DEFAULT_REGION, else the Region of the AWS CLI profile, else us-east-1.
export AWS_REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region 2>/dev/null || true)}}"
export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""
LAMBDA_ARCH="${LAMBDA_ARCH:-arm64}"        # arm64 or x86_64
MEMORY_MB="${MEMORY_MB:-1024}"
TIMEOUT_S="${TIMEOUT_S:-30}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-5}"    # upper bound on parallel requests (cost guard)
LOG_RETENTION_DAYS="${LOG_RETENTION_DAYS:-14}"
REQUEST_LOG="${REQUEST_LOG:-on}"          # on: keep a log of predictions in DynamoDB; off: no table
ROLE_NAME="$APP_NAME-lambda"
LOG_GROUP="/aws/lambda/$APP_NAME"
TABLE_NAME="$APP_NAME-requests"

cd "$(dirname "$0")/.."
step() { printf '\n==> %s\n' "$*"; }

case "$LAMBDA_ARCH" in
  arm64)  DOCKER_PLATFORM="linux/arm64" ;;
  x86_64) DOCKER_PLATFORM="linux/amd64" ;;
  *) echo "LAMBDA_ARCH must be arm64 or x86_64" >&2; exit 1 ;;
esac
[ -f model/model.bin ] || { echo "model/model.bin is missing: run 'uv run python train.py' first" >&2; exit 1; }

step "Checking AWS credentials"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
TAG="$(date -u +%Y%m%d-%H%M%S)"
IMAGE_URI="$REGISTRY/$APP_NAME:$TAG"
echo "account $ACCOUNT_ID, region $AWS_REGION, image $IMAGE_URI"

step "ECR repository"
if ! aws ecr describe-repositories --repository-names "$APP_NAME" >/dev/null 2>&1; then
  aws ecr create-repository --repository-name "$APP_NAME" \
    --image-scanning-configuration scanOnPush=true --query repository.repositoryUri --output text
fi
aws ecr put-lifecycle-policy --repository-name "$APP_NAME" \
  --lifecycle-policy-text file://deploy/ecr-lifecycle-policy.json >/dev/null

step "Building and pushing the image ($DOCKER_PLATFORM)"
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null
# --provenance=false: Lambda needs a plain image manifest, not an image index with attestations.
docker buildx build --platform "$DOCKER_PLATFORM" --provenance=false --sbom=false \
  --tag "$IMAGE_URI" --push .
MEDIA_TYPE="$(aws ecr describe-images --repository-name "$APP_NAME" --image-ids imageTag="$TAG" \
  --query 'imageDetails[0].imageManifestMediaType' --output text)"
echo "pushed manifest type: $MEDIA_TYPE"
case "$MEDIA_TYPE" in
  *index*|*list*) echo "The pushed image is an image index; Lambda needs a single-platform manifest." >&2; exit 1 ;;
esac

step "IAM role (write logs; the request log table is added below)"
if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" \
    --assume-role-policy-document file://deploy/trust-policy.json \
    --description "Execution role of the $APP_NAME Lambda function: may only write logs" \
    --query Role.Arn --output text
fi
aws iam attach-role-policy --role-name "$ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
ROLE_ARN="$(aws iam get-role --role-name "$ROLE_NAME" --query Role.Arn --output text)"

if [ "$REQUEST_LOG" = "on" ]; then
  step "Request log table (DynamoDB, provisioned 2 read / 2 write units)"
  # Provisioned mode on purpose: DynamoDB's always-free allowance (25 units per Region) covers
  # provisioned capacity, not on-demand requests. A burst above 2 writes per second is dropped
  # by the service's logger, never by the prediction.
  if ! aws dynamodb describe-table --table-name "$TABLE_NAME" >/dev/null 2>&1; then
    aws dynamodb create-table --table-name "$TABLE_NAME" \
      --attribute-definitions AttributeName=pk,AttributeType=S AttributeName=sk,AttributeType=S \
      --key-schema AttributeName=pk,KeyType=HASH AttributeName=sk,KeyType=RANGE \
      --billing-mode PROVISIONED --provisioned-throughput ReadCapacityUnits=2,WriteCapacityUnits=2 \
      --query TableDescription.TableStatus --output text
    aws dynamodb wait table-exists --table-name "$TABLE_NAME"
  fi
  TTL_STATUS="$(aws dynamodb describe-time-to-live --table-name "$TABLE_NAME" \
    --query TimeToLiveDescription.TimeToLiveStatus --output text)"
  case "$TTL_STATUS" in
    ENABLED|ENABLING) ;;
    *) aws dynamodb update-time-to-live --table-name "$TABLE_NAME" \
         --time-to-live-specification "Enabled=true,AttributeName=expires_at" >/dev/null ;;
  esac
  TABLE_ARN="$(aws dynamodb describe-table --table-name "$TABLE_NAME" --query Table.TableArn --output text)"
  # The function may add items to this one table and read them back; nothing else.
  aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name request-log --policy-document \
    "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"dynamodb:PutItem\",\"dynamodb:Query\"],\"Resource\":\"$TABLE_ARN\"}]}"
  FUNCTION_ENV="Variables={REQUEST_LOG_TABLE=$TABLE_NAME}"
else
  FUNCTION_ENV="Variables={}"
fi

step "Log group with $LOG_RETENTION_DAYS days retention"
aws logs create-log-group --log-group-name "$LOG_GROUP" 2>/dev/null || true
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days "$LOG_RETENTION_DAYS"

step "Lambda function"
if aws lambda get-function --function-name "$APP_NAME" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$APP_NAME" --image-uri "$IMAGE_URI" \
    --architectures "$LAMBDA_ARCH" --query LastUpdateStatus --output text
  aws lambda wait function-updated-v2 --function-name "$APP_NAME"
  aws lambda update-function-configuration --function-name "$APP_NAME" \
    --memory-size "$MEMORY_MB" --timeout "$TIMEOUT_S" --environment "$FUNCTION_ENV" \
    --query LastUpdateStatus --output text
  aws lambda wait function-updated-v2 --function-name "$APP_NAME"
else
  # A new IAM role needs some seconds before Lambda can use it, so a failed attempt is repeated.
  # The error of every attempt is shown: if it is not about the role, stop with Ctrl-C and fix it.
  created=""
  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
    if out="$(aws lambda create-function --function-name "$APP_NAME" \
         --package-type Image --code "ImageUri=$IMAGE_URI" --role "$ROLE_ARN" \
         --architectures "$LAMBDA_ARCH" --memory-size "$MEMORY_MB" --timeout "$TIMEOUT_S" \
         --environment "$FUNCTION_ENV" \
         --description "ComputeGuard Predict: GPU job failure prediction (FastAPI in a container)" \
         --query FunctionArn --output text 2>&1)"; then
      echo "$out"; created="yes"; break
    fi
    echo "attempt $attempt of 12 failed:" >&2
    echo "$out" >&2
    if [ "$attempt" -eq 1 ]; then
      echo "(a new IAM role needs some seconds before Lambda can use it, so the call is repeated;" >&2
      echo " if the error above is not about the role, stop with Ctrl-C and fix it)" >&2
    fi
    [ "$attempt" -eq 12 ] || { echo "trying again in 10 s" >&2; sleep 10; }
  done
  [ -n "$created" ] || { echo "could not create the Lambda function" >&2; exit 1; }
  aws lambda wait function-active-v2 --function-name "$APP_NAME"
fi

step "Limit parallel requests to $MAX_CONCURRENCY"
# Not possible in an account with a small Lambda quota (AWS keeps 100 unreserved): then only warn.
if ! CONCURRENCY_ERROR="$(aws lambda put-function-concurrency --function-name "$APP_NAME" \
       --reserved-concurrent-executions "$MAX_CONCURRENCY" 2>&1 >/dev/null)"; then
  echo "WARNING: no concurrency limit was set; only the account quota limits this public URL." >&2
  echo "$CONCURRENCY_ERROR" >&2
fi

step "Public Function URL"
if ! aws lambda get-function-url-config --function-name "$APP_NAME" >/dev/null 2>&1; then
  aws lambda create-function-url-config --function-name "$APP_NAME" --auth-type NONE >/dev/null
fi
# A public URL needs two statements in the function's resource policy (required since Oct 2025).
# Only "this statement already exists" is tolerated; any other error stops the script, because
# without both statements the URL answers 403.
add_public_permission() {  # $1 = statement id, the rest = the permission
  local sid="$1" out; shift
  if out="$(aws lambda add-permission --function-name "$APP_NAME" --statement-id "$sid" \
              --principal "*" "$@" 2>&1)"; then return 0; fi
  case "$out" in
    *"already exists"*) return 0 ;;
    *) echo "could not add the permission $sid:" >&2; echo "$out" >&2; return 1 ;;
  esac
}
add_public_permission PublicFunctionUrl       --action lambda:InvokeFunctionUrl --function-url-auth-type NONE
add_public_permission PublicFunctionUrlInvoke --action lambda:InvokeFunction --invoked-via-function-url
URL="$(aws lambda get-function-url-config --function-name "$APP_NAME" --query FunctionUrl --output text)"
URL="${URL%/}"

step "Smoke test"
./deploy/smoke_test.sh "$URL"

printf '\nDeployed. Service URL: %s\nInteractive docs:      %s/docs\n' "$URL" "$URL"
printf 'Delete everything:     AWS_REGION=%s APP_NAME=%s ./deploy/teardown.sh\n' "$AWS_REGION" "$APP_NAME"
