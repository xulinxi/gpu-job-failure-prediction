#!/usr/bin/env bash
# Update the running Lambda function to an image built from this checkout, and go back to the
# previous image if the new one does not pass the checks. This is the path the automatic
# deployment uses (.github/workflows/retrain.yml): unlike deploy.sh it creates nothing, so the
# identity that runs it only needs to push to the one ECR repository and to update the one
# function (deploy/github_deploy_role.sh creates such a role for GitHub Actions).
#
# Usage (from the repository root, after deploy.sh has created everything once)
#   ./deploy/update.sh
set -euo pipefail

APP_NAME="${APP_NAME:-computeguard-predict}"
export AWS_REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
export AWS_PAGER=""
LAMBDA_ARCH="${LAMBDA_ARCH:-arm64}"
cd "$(dirname "$0")/.."
step() { printf '\n==> %s\n' "$*"; }

case "$LAMBDA_ARCH" in
  arm64)  DOCKER_PLATFORM="linux/arm64" ;;
  x86_64) DOCKER_PLATFORM="linux/amd64" ;;
  *) echo "LAMBDA_ARCH must be arm64 or x86_64" >&2; exit 1 ;;
esac

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
# In GitHub Actions the logs of a public repository are public: keep the account id out of them.
[ -z "${GITHUB_ACTIONS:-}" ] || echo "::add-mask::$ACCOUNT_ID"
REGISTRY="$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
TAG="${IMAGE_TAG:-$(date -u +%Y%m%d-%H%M%S)}"
IMAGE_URI="$REGISTRY/$APP_NAME:$TAG"

step "Current state of the function"
PREVIOUS_IMAGE="$(aws lambda get-function --function-name "$APP_NAME" --query Code.ImageUri --output text)"
URL="$(aws lambda get-function-url-config --function-name "$APP_NAME" --query FunctionUrl --output text)"
URL="${URL%/}"
echo "running image tag: ${PREVIOUS_IMAGE##*:}"

step "Building and pushing the image ($DOCKER_PLATFORM), tag $TAG"
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null
docker buildx build --platform "$DOCKER_PLATFORM" --provenance=false --sbom=false --tag "$IMAGE_URI" --push .

step "Updating the function"
aws lambda update-function-code --function-name "$APP_NAME" --image-uri "$IMAGE_URI" \
  --query LastUpdateStatus --output text
aws lambda wait function-updated-v2 --function-name "$APP_NAME"

step "Checks on the live service: smoke test, then answers against the model in this checkout"
if ./deploy/smoke_test.sh "$URL" && python3 deploy/live_parity.py "$URL"; then
  printf '\nUpdated. The service runs image tag %s\n' "$TAG"
  exit 0
fi

step "The new image failed the checks: going back to image tag ${PREVIOUS_IMAGE##*:}"
aws lambda update-function-code --function-name "$APP_NAME" --image-uri "$PREVIOUS_IMAGE" \
  --query LastUpdateStatus --output text
aws lambda wait function-updated-v2 --function-name "$APP_NAME"
./deploy/smoke_test.sh "$URL" || echo "WARNING: the previous image does not pass the smoke test either" >&2
# Remove the failed image: the repository keeps only its two newest images, and a row of failed
# attempts must not push the image that is running out of it.
aws ecr batch-delete-image --repository-name "$APP_NAME" --image-ids imageTag="$TAG" \
  --query 'length(imageIds)' --output text >/dev/null || echo "WARNING: could not delete the failed image $TAG" >&2
echo "ROLLED BACK: the service runs the previous image again" >&2
exit 1
