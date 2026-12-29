#!/usr/bin/env bash
# Promote a newly trained model, but only if it passes the release gate and the tests.
#
# Usage (from the repository root)
#   uv run python train.py --output candidate/model.bin --test-cases candidate/api_cases.json
#   ./deploy/release.sh candidate
#
# Steps
#   1. release gate: the candidate must not be worse than the committed model
#      (monitoring/release_gate.py); a blocked candidate stops here and nothing is changed
#   2. the candidate's model, metrics and example requests replace the committed ones
#   3. the tests run against the new model (fixed quality floors, API answers equal to the
#      offline predictions); if they fail, the three files are put back
# It does not commit and it does not deploy: look at `git diff --stat`, commit, and then run
# ./deploy/deploy.sh, which ends with a smoke test of the live service.
set -euo pipefail
CANDIDATE="${1:?usage: ./deploy/release.sh <folder with model.bin, metrics.json and api_cases.json>}"
CANDIDATE="$(cd "$CANDIDATE" && pwd)"
cd "$(dirname "$0")/.."
step() { printf '\n==> %s\n' "$*"; }

for name in model.bin metrics.json api_cases.json; do
  [ -f "$CANDIDATE/$name" ] || { echo "missing $CANDIDATE/$name (train.py writes all three)" >&2; exit 1; }
done

step "1/3 Release gate: candidate against the committed model"
# With the result of monitoring/paired_gate.py next to the candidate, the paired comparison decides.
PAIRED=()
[ -f "$CANDIDATE/paired_gate.json" ] && PAIRED=(--paired "$CANDIDATE/paired_gate.json")
uv run --frozen python monitoring/release_gate.py --candidate "$CANDIDATE/metrics.json" \
  --report "$CANDIDATE/gate_report.md" ${PAIRED[@]+"${PAIRED[@]}"} \
  || { echo "The candidate is blocked. Nothing was changed." >&2; exit 1; }

step "2/3 Replace the committed model with the candidate"
BACKUP="$(mktemp -d)"
cp model/model.bin model/metrics.json tests/fixtures/api_cases.json "$BACKUP/"
restore() {
  cp "$BACKUP/model.bin" "$BACKUP/metrics.json" model/
  cp "$BACKUP/api_cases.json" tests/fixtures/
  echo "The tests failed with the candidate. The previous model was put back." >&2
}
cp "$CANDIDATE/model.bin" "$CANDIDATE/metrics.json" model/
cp "$CANDIDATE/api_cases.json" tests/fixtures/

step "3/3 Tests with the new model"
# An automatic release (RELEASE_MODE=automatic, used by the workflow) leaves out the few tests
# marked "documented": they pin numbers the README quotes for the committed model, which a new
# model changes by design. Everything else runs, including the comparison of the service with
# the candidate's own recorded predictions.
if [ "${RELEASE_MODE:-manual}" = "automatic" ]; then
  uv run --frozen pytest -q -m "not documented" || { restore; exit 1; }
else
  uv run --frozen pytest -q || { restore; exit 1; }
fi

cat <<'TEXT'

The candidate passed the release gate and the tests, and is now the model in model/.
Nothing was committed or deployed. Next:
  git diff --stat                      # what changed
  git commit -am "Retrain the model"   # after looking at it
  ./deploy/deploy.sh                   # build, deploy, smoke test of the live service
TEXT
