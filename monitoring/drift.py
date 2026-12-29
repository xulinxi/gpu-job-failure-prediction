"""Drift report: does the data the model sees still look like the data it was trained on?

Usage:
    python monitoring/drift.py                    # needs the raw trace (download_data.py)
    python monitoring/drift.py --data-dir data/raw --output monitoring

The saved model was trained on weeks 0-5 of the trace. This script replays all eight weeks as
if they arrived one after another and compares every week with the training weeks:

  * input drift:  population stability index (PSI) of each numeric feature and of the three
                  categorical features;
  * score drift:  PSI of the predicted probabilities;
  * label drift:  the failure rate (known only later, once the jobs have ended);
  * quality:      ROC AUC, share of flagged jobs, recall and cost per 1,000 jobs.

It writes drift_report.json and drift_report.md. With --fail-on-alert it also works as a
scheduled check: the exit code is 2 when the predicted probabilities of the newest week (or of
the week given with --week) have shifted beyond the alert level, so the job that runs it fails
and its owner is notified. Shifts of single features are printed as warnings and do not fail
the check: on this trace a few of them cross the level in almost every week.

   python monitoring/drift.py --output /tmp/drift --fail-on-alert
 Weeks 0-5 are the training weeks, so their
quality numbers are in-sample and only weeks 6-7 say anything about unseen data.

PSI = sum over bins of (share_now - share_reference) * ln(share_now / share_reference).
The usual reading, used here for the alert levels: below 0.1 stable, 0.1 to 0.25 worth a look,
above 0.25 a clear shift. These levels are a convention, not a property of this data set.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402

WATCH, ALERT = 0.1, 0.25      # PSI levels
N_BINS = 10
FLOOR = 1e-4                  # smallest share of a bin, so that the logarithm is defined
SCORE_EDGES = np.linspace(0.0, 1.0, N_BINS + 1)


def psi_from_shares(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI of two sets of bin shares (each sums to 1). Empty bins are floored at FLOOR."""
    reference = np.clip(np.asarray(reference, dtype=float), FLOOR, None)
    current = np.clip(np.asarray(current, dtype=float), FLOOR, None)
    return float(np.sum((current - reference) * np.log(current / reference)))


def numeric_edges(reference: np.ndarray, bins: int = N_BINS) -> np.ndarray:
    """Bin edges at the quantiles of the reference values; repeated edges are merged.

    Many features here are mostly 0 (counts), so several quantiles coincide. The outer edges
    are open, so values outside the reference range fall into the first or last bin.
    """
    inner = np.unique(np.quantile(np.asarray(reference, dtype=float), np.linspace(0, 1, bins + 1)[1:-1]))
    return np.concatenate(([-np.inf], inner, [np.inf]))


def shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of the values in each bin (left edge excluded, right edge included)."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError("cannot compute shares of an empty sample")
    counts = np.bincount(np.searchsorted(edges[1:-1], values, side="left"), minlength=len(edges) - 1)
    return counts / len(values)


def numeric_psi(reference: np.ndarray, current: np.ndarray, bins: int = N_BINS) -> float:
    edges = numeric_edges(reference, bins)
    return psi_from_shares(shares(reference, edges), shares(current, edges))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """PSI over the categories of the reference; categories that are new count as one bin."""
    categories = sorted(reference.unique())
    ref = reference.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    now_counts = current.value_counts(normalize=True)
    now = now_counts.reindex(categories, fill_value=0.0).to_numpy()
    unseen = float(now_counts[~now_counts.index.isin(categories)].sum())
    return psi_from_shares(np.append(ref, 0.0), np.append(now, unseen))


def level(psi: float) -> str:
    return "alert" if psi >= ALERT else "watch" if psi >= WATCH else "stable"


def weekly_report(X: pd.DataFrame, y: np.ndarray, week: np.ndarray, scores: np.ndarray, threshold: float,
                  fn_cost: float, reference_weeks: list[int]) -> list[dict]:
    """One entry per week: size, label, score and quality numbers and the PSI of every feature."""
    reference = np.isin(week, reference_weeks)
    edges = {name: numeric_edges(X.loc[reference, name].to_numpy()) for name in F.NUMERIC_FEATURES}
    reference_shares = {name: shares(X.loc[reference, name].to_numpy(), edges[name]) for name in F.NUMERIC_FEATURES}
    reference_scores = shares(scores[reference], SCORE_EDGES)
    reference_rate = float(y[reference].mean())

    report = []
    for k in sorted(np.unique(week)):
        rows = week == k
        Xk, yk, pk = X[rows], y[rows], scores[rows]
        feature_psi = {name: psi_from_shares(reference_shares[name], shares(Xk[name].to_numpy(), edges[name]))
                       for name in F.NUMERIC_FEATURES}
        feature_psi.update({name: categorical_psi(X.loc[reference, name], Xk[name]) for name in F.CATEGORICAL_FEATURES})
        flagged = pk >= threshold
        false_alarms, missed = int((flagged & (yk == 0)).sum()), int((~flagged & (yk == 1)).sum())
        score_psi = psi_from_shares(reference_scores, shares(pk, SCORE_EDGES))
        top = sorted(feature_psi.items(), key=lambda item: item[1], reverse=True)[:3]
        report.append({
            "week": int(k),
            "role": "training" if k in reference_weeks else "unseen",
            "jobs": int(rows.sum()),
            "failure_rate": float(yk.mean()),
            "failure_rate_change": float(yk.mean() - reference_rate),
            "mean_score": float(pk.mean()),
            "score_psi": score_psi,
            "score_level": level(score_psi),
            "features_on_alert": sorted(name for name, value in feature_psi.items() if value >= ALERT),
            "features_on_watch": sorted(name for name, value in feature_psi.items() if WATCH <= value < ALERT),
            "largest_feature_psi": [{"feature": name, "psi": round(value, 4)} for name, value in top],
            "auc": float(roc_auc_score(yk, pk)),
            "flagged_share": float(flagged.mean()),
            "recall": float((flagged & (yk == 1)).sum() / max(int((yk == 1).sum()), 1)),
            "cost_per_1000": (false_alarms + fn_cost * missed) / len(yk) * 1000.0,
            "feature_psi": {name: round(value, 4) for name, value in feature_psi.items()},
        })
    return report


def check_week(report: list[dict], week: int | None = None) -> tuple[bool, str]:
    """Is the given week (default: the newest one) free of a score alert? Returns (ok, message)."""
    by_week = {w["week"]: w for w in report}
    if week is None:
        week = max(by_week)
    if week not in by_week:
        raise ValueError(f"week {week} is not in the report (weeks {min(by_week)} to {max(by_week)})")
    w = by_week[week]
    lines = [f"week {week}: score PSI {w['score_psi']:.3f} ({w['score_level']}), failure rate {w['failure_rate']:.1%} "
             f"({w['failure_rate_change'] * 100:+.1f} points against the training weeks), {w['jobs']:,} jobs"]
    if w["features_on_alert"]:
        lines.append(f"warning: {len(w['features_on_alert'])} feature(s) above the alert level: "
                     + ", ".join(w["features_on_alert"]))
    ok = w["score_level"] != "alert"
    lines.append("drift check passed" if ok else
                 f"DRIFT ALERT: the predicted probabilities of week {week} have shifted (PSI >= {ALERT}); "
                 "look at the report and consider retraining")
    return ok, "\n".join(lines)


def to_markdown(report: list[dict], reference_weeks: list[int], threshold: float) -> str:
    lines = [
        "# Drift report",
        "",
        f"Reference: training weeks {min(reference_weeks)} to {max(reference_weeks)}. Decision threshold {threshold}.",
        "Written by `monitoring/drift.py`; do not edit by hand.",
        "",
        f"PSI levels: below {WATCH} stable, {WATCH} to {ALERT} watch, above {ALERT} alert. Quality numbers of the",
        "training weeks are in-sample; only the unseen weeks measure the model on new data.",
        "",
        "| Week | Role | Jobs | Failure rate | Score PSI | Features on alert | ROC AUC | Flagged | Recall | Cost per 1,000 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for w in report:
        lines.append(
            f"| {w['week']} | {w['role']} | {w['jobs']:,} | {w['failure_rate']:.1%} | {w['score_psi']:.3f} ({w['score_level']}) "
            f"| {len(w['features_on_alert'])} | {w['auc']:.3f} | {w['flagged_share']:.1%} | {w['recall']:.1%} | {w['cost_per_1000']:.0f} |")
    lines += ["", "## Largest feature shifts per week", "", "| Week | Feature | PSI |", "|---|---|---|"]
    for w in report:
        for item in w["largest_feature_psi"]:
            lines.append(f"| {w['week']} | `{item['feature']}` | {item['psi']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"), help="folder with the raw trace tables")
    parser.add_argument("--model", default=str(ROOT / "model" / "model.bin"), help="model file written by train.py")
    parser.add_argument("--output", default=str(ROOT / "monitoring"), help="folder for drift_report.json and .md")
    parser.add_argument("--fail-on-alert", action="store_true",
                        help="exit with code 2 when the scores of the checked week are on alert")
    parser.add_argument("--week", type=int, help="week to check with --fail-on-alert (default: the newest)")
    args = parser.parse_args()

    with open(args.model, "rb") as f_in:
        artifact = pickle.load(f_in)
    metadata = artifact["metadata"]
    first, last = metadata["train_weeks"]
    reference_weeks = list(range(first, last + 1))

    jobs = F.build_job_table(F.load_raw(args.data_dir))
    rows = F.modelling_rows(F.add_calendar(F.add_history_features(jobs, jobs)))
    X = F.make_feature_frame(rows)
    y = rows["failed"].to_numpy().astype(int)
    week = rows["week"].to_numpy()
    scores = artifact["pipeline"].predict_proba(X)[:, 1]

    report = weekly_report(X, y, week, scores, artifact["threshold"], metadata["fn_cost"], reference_weeks)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {"reference_weeks": reference_weeks, "threshold": artifact["threshold"],
               "psi_levels": {"watch": WATCH, "alert": ALERT}, "weeks": report}
    (output / "drift_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "drift_report.md").write_text(to_markdown(report, reference_weeks, artifact["threshold"]))
    for w in report:
        print(f"week {w['week']} ({w['role']:8s}) jobs {w['jobs']:>7,}  failure rate {w['failure_rate']:.1%}  "
              f"score PSI {w['score_psi']:.3f} ({w['score_level']})  AUC {w['auc']:.3f}  "
              f"features on alert: {len(w['features_on_alert'])}")
    print(f"wrote {output / 'drift_report.json'} and {output / 'drift_report.md'}")
    if args.fail_on_alert:
        ok, message = check_week(report, args.week)
        print(message)
        if not ok:
            sys.exit(2)


if __name__ == "__main__":
    main()
