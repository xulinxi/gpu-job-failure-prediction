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
# What it creates (names and sizes can be overridden with environment variables)
#   * ECR repository         $APP_NAME               private, keeps the two newest images
#   * IAM role               $APP_NAME-lambda        may only write logs
#   * CloudWatch log group   /aws/lambda/$APP_NAME   14 days retention
#   * Lambda function        $APP_NAME               container image, 1024 MB, 30 s timeout
#   * Function URL           public, no authentication (anyone with the URL can call it)
#
# The script can be run again at any time: existing resources are reused.
set -euo pipefail

APP_NAME="${APP_NAME:-computeguard-predict}"
export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""
LAMBDA_ARCH="${LAMBDA_ARCH:-arm64}"        # arm64 or x86_64
MEMORY_MB="${MEMORY_MB:-1024}"
TIMEOUT_S="${TIMEOUT_S:-30}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-5}"    # upper bound on parallel requests (cost guard)
LOG_RETENTION_DAYS="${LOG_RETENTION_DAYS:-14}"
ROLE_NAME="$APP_NAME-lambda"
LOG_GROUP="/aws/lambda/$APP_NAME"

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

step "IAM role (write logs only)"
if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" \
    --assume-role-policy-document file://deploy/trust-policy.json \
    --description "Execution role of the $APP_NAME Lambda function: may only write logs" \
    --query Role.Arn --output text
fi
aws iam attach-role-policy --role-name "$ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
ROLE_ARN="$(aws iam get-role --role-name "$ROLE_NAME" --query Role.Arn --output text)"

step "Log group with $LOG_RETENTION_DAYS days retention"
aws logs create-log-group --log-group-name "$LOG_GROUP" 2>/dev/null || true
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days "$LOG_RETENTION_DAYS"

step "Lambda function"
if aws lambda get-function --function-name "$APP_NAME" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$APP_NAME" --image-uri "$IMAGE_URI" \
    --query LastUpdateStatus --output text
  aws lambda wait function-updated-v2 --function-name "$APP_NAME"
  aws lambda update-function-configuration --function-name "$APP_NAME" \
    --memory-size "$MEMORY_MB" --timeout "$TIMEOUT_S" --query LastUpdateStatus --output text
  aws lambda wait function-updated-v2 --function-name "$APP_NAME"
else
  created=""
  for attempt in 1 2 3 4 5 6; do   # a new IAM role needs a few seconds before Lambda can use it
    if aws lambda create-function --function-name "$APP_NAME" \
         --package-type Image --code "ImageUri=$IMAGE_URI" --role "$ROLE_ARN" \
         --architectures "$LAMBDA_ARCH" --memory-size "$MEMORY_MB" --timeout "$TIMEOUT_S" \
         --description "ComputeGuard Predict: GPU job failure prediction (FastAPI in a container)" \
         --query FunctionArn --output text; then
      created="yes"; break
    fi
    echo "the new role is not usable yet, retrying in 10 s ($attempt/6)"; sleep 10
  done
  [ -n "$created" ] || { echo "could not create the Lambda function" >&2; exit 1; }
  aws lambda wait function-active-v2 --function-name "$APP_NAME"
fi

step "Limit parallel requests to $MAX_CONCURRENCY"
aws lambda put-function-concurrency --function-name "$APP_NAME" \
  --reserved-concurrent-executions "$MAX_CONCURRENCY" >/dev/null 2>&1 \
  || echo "skipped: this account's concurrency quota is too small to reserve a part of it"

step "Public Function URL"
if ! aws lambda get-function-url-config --function-name "$APP_NAME" >/dev/null 2>&1; then
  aws lambda create-function-url-config --function-name "$APP_NAME" --auth-type NONE >/dev/null
fi
# A public URL needs two statements in the function's resource policy (required since Oct 2025).
aws lambda add-permission --function-name "$APP_NAME" --statement-id PublicFunctionUrl \
  --action lambda:InvokeFunctionUrl --principal "*" --function-url-auth-type NONE >/dev/null 2>&1 || true
aws lambda add-permission --function-name "$APP_NAME" --statement-id PublicFunctionUrlInvoke \
  --action lambda:InvokeFunction --principal "*" --invoked-via-function-url >/dev/null 2>&1 || true
URL="$(aws lambda get-function-url-config --function-name "$APP_NAME" --query FunctionUrl --output text)"
URL="${URL%/}"

step "Smoke test"
./deploy/smoke_test.sh "$URL"

printf '\nDeployed. Service URL: %s\nInteractive docs:      %s/docs\n' "$URL" "$URL"
