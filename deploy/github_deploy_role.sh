#!/usr/bin/env bash
# Create the IAM role that lets GitHub Actions of ONE repository and branch update this service,
# without any stored key: the workflow proves who it is with a short-lived token (OpenID Connect).
#
# Usage (once, from the repository root, with credentials that may manage IAM)
#   GITHUB_REPO=owner/name ./deploy/github_deploy_role.sh
# It prints the role's ARN: store it as the repository secret AWS_DEPLOY_ROLE_ARN
#   gh secret set AWS_DEPLOY_ROLE_ARN --body <the ARN>
#
# What the role may do, and nothing else:
#   * log in to ECR, push images to the repository $APP_NAME and delete an image there
#     (update.sh removes the image of a failed attempt after going back)
#   * read and update the code of the Lambda function $APP_NAME, read its URL
# It cannot create or delete any resource, cannot touch IAM, and cannot be assumed from a pull
# request, a fork or another branch.
#
# The account needs GitHub's identity provider (token.actions.githubusercontent.com). An account
# can have only one, so this script uses the existing one and creates it only with
# CREATE_PROVIDER=yes. deploy/teardown.sh deletes the role; the provider is left alone because
# other projects in the account may use it.
set -euo pipefail

APP_NAME="${APP_NAME:-computeguard-predict}"
GITHUB_REPO="${GITHUB_REPO:?set GITHUB_REPO=owner/name}"
BRANCH="${BRANCH:-main}"
export AWS_REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
export AWS_PAGER=""
ROLE_NAME="$APP_NAME-github-deploy"
ISSUER="token.actions.githubusercontent.com"
# The "sub" of the token names the repository. Repositories with immutable subjects carry the
# owner and repository ids in it (repo:owner@id/name@id), others the classic repo:owner/name.
# GitHub reports the exact prefix; SUBJECT_PREFIX overrides it, and without the gh CLI the
# classic form is used.
SUBJECT_PREFIX="${SUBJECT_PREFIX:-$(gh api "repos/$GITHUB_REPO/actions/oidc/customization/sub" \
  --jq '.sub_claim_prefix // empty' 2>/dev/null || true)}"
SUBJECT_PREFIX="${SUBJECT_PREFIX:-repo:$GITHUB_REPO}"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
PROVIDER_ARN="arn:aws:iam::$ACCOUNT_ID:oidc-provider/$ISSUER"
if ! aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$PROVIDER_ARN" >/dev/null 2>&1; then
  if [ "${CREATE_PROVIDER:-no}" = "yes" ]; then
    aws iam create-open-id-connect-provider --url "https://$ISSUER" --client-id-list sts.amazonaws.com >/dev/null
  else
    echo "The account has no identity provider for $ISSUER yet." >&2
    echo "Create it once (CREATE_PROVIDER=yes $0), or let the project that owns it create it first." >&2
    exit 1
  fi
fi

TRUST="$(cat <<JSON
{"Version": "2012-10-17", "Statement": [{
  "Effect": "Allow",
  "Principal": {"Federated": "$PROVIDER_ARN"},
  "Action": "sts:AssumeRoleWithWebIdentity",
  "Condition": {"StringEquals": {
    "$ISSUER:aud": "sts.amazonaws.com",
    "$ISSUER:sub": "$SUBJECT_PREFIX:ref:refs/heads/$BRANCH"}}}]}
JSON
)"
POLICY="$(cat <<JSON
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"},
  {"Effect": "Allow",
   "Action": ["ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart",
              "ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
              "ecr:BatchDeleteImage"],
   "Resource": "arn:aws:ecr:$AWS_REGION:$ACCOUNT_ID:repository/$APP_NAME"},
  {"Effect": "Allow",
   "Action": ["lambda:GetFunction", "lambda:GetFunctionConfiguration", "lambda:GetFunctionUrlConfig",
              "lambda:UpdateFunctionCode"],
   "Resource": "arn:aws:lambda:$AWS_REGION:$ACCOUNT_ID:function:$APP_NAME"}]}
JSON
)"

if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$ROLE_NAME" --policy-document "$TRUST"
else
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document "$TRUST" --max-session-duration 3600 \
    --description "GitHub Actions of $GITHUB_REPO ($BRANCH) may update the $APP_NAME service" >/dev/null
fi
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name deploy --policy-document "$POLICY"
aws iam get-role --role-name "$ROLE_NAME" --query Role.Arn --output text
