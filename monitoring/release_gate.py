"""Release gate: may a newly trained model replace the one that is deployed?

Usage:
    python train.py --output candidate/model.bin --test-cases candidate/api_cases.json
    python monitoring/release_gate.py --candidate candidate/metrics.json
    python monitoring/release_gate.py --candidate candidate/metrics.json --baseline model/metrics.json \
        --report candidate/gate_report.md

The candidate is compared with the baseline, which is the committed model (model/metrics.json,
the one the service runs). Both files are written by train.py. The exit code is 0 when the
candidate may be released and 1 when it is blocked, so a pipeline stops before the deployment.

The quality gate in tests/test_monitoring.py checks a model against fixed floors. This gate
checks it against the model it would replace: a candidate that is clearly above every floor can
still be worse than what is running. On each measure the candidate may be worse by a small
tolerance, because retraining on slightly different data moves every number a little; a model
that is better passes without limit.

The tolerances are choices, not properties of the data: one hundredth of AUC on a single test
week is about the difference between the model families compared in the notebook.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (name, path into metrics.json, which direction is better, how much worse the candidate may be)
CHECKS = [
    ("Mean cross-validated AUC", ("cross_validation", "mean_auc"), "higher", 0.005),
    ("AUC, normal test week", ("test", "week_7_normal", "auc"), "higher", 0.010),
    ("AUC, without the largest user", ("test", "without_largest_user", "auc"), "higher", 0.010),
    ("Brier score, normal test week", ("test", "week_7_normal", "brier"), "lower", 0.005),
    ("Cost per 1,000 jobs, normal test week", ("test", "week_7_normal", "cost_per_1000"), "lower", 10.0),
]
# The two models are only comparable when they were evaluated the same way.
MUST_MATCH = ["test_weeks", "fn_cost", "fail_lag_hours"]


def lookup(metrics: dict, path: tuple[str, ...]) -> float:
    value = metrics
    for key in path:
        value = value[key]
    return float(value)


def compare(candidate: dict, baseline: dict) -> list[dict]:
    """One entry per check: the two values, the change, the tolerance and whether it passes."""
    results = []
    for key in MUST_MATCH:
        same = candidate.get(key) == baseline.get(key)
        results.append({"check": f"Same evaluation setup: {key}", "baseline": baseline.get(key),
                        "candidate": candidate.get(key), "change": None, "tolerance": None, "passed": same})
    for name, path, better, tolerance in CHECKS:
        try:
            old, new = lookup(baseline, path), lookup(candidate, path)
        except (KeyError, TypeError, ValueError):
            results.append({"check": name, "baseline": None, "candidate": None, "change": None,
                            "tolerance": tolerance, "passed": False})
            continue
        worse_by = (old - new) if better == "higher" else (new - old)
        passed = worse_by <= tolerance and new == new      # new == new is False for NaN
        results.append({"check": name, "baseline": old, "candidate": new, "change": new - old,
                        "tolerance": tolerance, "better": better, "passed": bool(passed)})
    return results


def released(results: list[dict]) -> bool:
    return all(result["passed"] for result in results)


# Training the same data on other hardware moves the last digits (the committed model was
# trained on macOS/arm64, the workflow trains on Linux/x86-64): differences below these sizes
# are the same model, not a new one.
NOISE = {"higher": 0.001, "lower": 0.001, "cost": 1.0, "threshold": 0.005}


def same_model(candidate: dict, baseline: dict) -> bool:
    """True if the candidate is the committed model again, up to numerical noise."""
    if any(candidate.get(key) != baseline.get(key) for key in MUST_MATCH + ["train_weeks", "train_jobs", "params"]):
        return False
    try:
        if abs(float(candidate["threshold"]) - float(baseline["threshold"])) > NOISE["threshold"]:
            return False
        for name, path, better, _ in CHECKS:
            noise = NOISE["cost"] if path[-1] == "cost_per_1000" else NOISE[better]
            if not abs(lookup(candidate, path) - lookup(baseline, path)) <= noise:
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def compare_with_paired(candidate: dict, baseline: dict, paired: dict) -> list[dict]:
    """The gate when both models were scored on the same jobs (monitoring/paired_gate.py).

    The evaluation setup must still match. The fixed tolerances are then shown for information
    only (they always pass here): the verdict comes from the intervals of the paired differences.
    """
    results = []
    for r in compare(candidate, baseline):
        if r["tolerance"] is not None:
            r = {**r, "passed": True, "check": r["check"] + " (information only)"}
        results.append(r)
    for name, m in paired["measures"].items():
        results.append({"check": f"Paired on week {paired['week']}: {name}, interval {m['low']:+.4f} to {m['high']:+.4f}",
                        "baseline": m["old"], "candidate": m["new"], "change": m["difference"],
                        "tolerance": None, "passed": m["verdict"] != "worse"})
    return results


def decision(candidate: dict, baseline: dict, paired: dict | None = None) -> str:
    """blocked: worse than the deployed model; same: nothing new; release: a new model that may go live."""
    results = compare_with_paired(candidate, baseline, paired) if paired else compare(candidate, baseline)
    if not released(results):
        return "blocked"
    return "same" if same_model(candidate, baseline) else "release"


def fmt(value) -> str:
    if value is None:
        return "missing"
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}"
    return str(value)


def to_markdown(results: list[dict], candidate: dict, baseline: dict) -> str:
    verdict = "RELEASE ALLOWED" if released(results) else "RELEASE BLOCKED"
    lines = [
        f"# Release gate: {verdict}",
        "",
        f"Baseline (deployed) trained at {baseline.get('trained_at', 'unknown')}; "
        f"candidate trained at {candidate.get('trained_at', 'unknown')}.",
        "",
        "| Check | Deployed | Candidate | Change | May be worse by | Result |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        change = "" if r["change"] is None else f"{r['change']:+.4f}" if abs(r["change"]) < 10 else f"{r['change']:+.1f}"
        tolerance = "" if r["tolerance"] is None else fmt(float(r["tolerance"]))
        lines.append(f"| {r['check']} | {fmt(r['baseline'])} | {fmt(r['candidate'])} | {change} | {tolerance} "
                     f"| {'pass' if r['passed'] else '**FAIL**'} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, help="metrics.json of the newly trained model")
    parser.add_argument("--baseline", default=str(ROOT / "model" / "metrics.json"),
                        help="metrics.json of the deployed model (default: model/metrics.json)")
    parser.add_argument("--report", help="also write the comparison to this Markdown file")
    parser.add_argument("--paired", help="result of monitoring/paired_gate.py for the same candidate: if given, "
                        "its intervals decide and the fixed tolerances are shown for information only")
    parser.add_argument("--decision-file", help="also write the decision (blocked, same or release) to this file")
    args = parser.parse_args()

    candidate = json.loads(Path(args.candidate).read_text())
    baseline = json.loads(Path(args.baseline).read_text())
    paired = json.loads(Path(args.paired).read_text()) if args.paired else None
    results = compare_with_paired(candidate, baseline, paired) if paired else compare(candidate, baseline)
    text = to_markdown(results, candidate, baseline)
    verdict = decision(candidate, baseline, paired)
    text += {"blocked": "\nDecision: **blocked**, the deployed model stays.\n",
             "same": "\nDecision: **same model** (differences are numerical noise), nothing new to release.\n",
             "release": "\nDecision: **release**, the candidate is a new model and not worse than the deployed one.\n"}[verdict]
    print(text)
    if args.decision_file:
        Path(args.decision_file).write_text(verdict + "\n")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text)
    return 0 if released(results) else 1


if __name__ == "__main__":
    sys.exit(main())
