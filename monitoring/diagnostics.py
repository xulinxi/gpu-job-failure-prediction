"""Four checks of the committed model that a single AUC hides. Writes diagnostics_report.md / .json.

    uv run python monitoring/diagnostics.py        # needs the raw trace, under a minute

1. How sure is the AUC of one week?        Interval from resampling users (monitoring/paired.py).
2. Can a stated probability be taken literally?   Calibration in fixed probability bins on the
   normal test week, with the number of jobs per bin, and a recalibration fitted on the
   validation weeks to see whether it would repair the top bins.
3. Does the model rank jobs of the same user?   AUC inside each user, against the overall AUC.
4. Which jobs was the model never evaluated on?   Jobs without a final status.

Nothing here changes the model; it documents how its output should be read.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402
import train as T  # noqa: E402
from monitoring import paired as P  # noqa: E402

NORMAL_WEEK = 7
BIN_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
HIGH = 0.7                     # "the model is quite sure" starts here
MIN_USER_JOBS = 30


def calibration_table(y: np.ndarray, p: np.ndarray, edges: list[float] = BIN_EDGES) -> list[dict]:
    """Per fixed probability bin: jobs, mean predicted probability, observed failure rate."""
    index = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    table = []
    for b in range(len(edges) - 1):
        mask = index == b
        table.append({"from": edges[b], "to": edges[b + 1], "jobs": int(mask.sum()),
                      "mean_predicted": float(p[mask].mean()) if mask.any() else None,
                      "observed": float(y[mask].mean()) if mask.any() else None})
    return table


def within_user_auc(y: np.ndarray, p: np.ndarray, users: np.ndarray, min_jobs: int = MIN_USER_JOBS) -> dict:
    """AUC computed separately inside each user with enough jobs and both outcomes."""
    frame = pd.DataFrame({"y": y, "p": p, "user": users})
    aucs, sizes = [], []
    for _, g in frame.groupby("user", sort=False):
        if len(g) >= min_jobs and 0 < g["y"].sum() < len(g):
            aucs.append(P.auc(g["y"].to_numpy(), g["p"].to_numpy()))
            sizes.append(len(g))
    return {"users": len(aucs), "jobs": int(np.sum(sizes)), "min_jobs": min_jobs,
            "mean": float(np.mean(aucs)), "weighted_by_jobs": float(np.average(aucs, weights=sizes)),
            "median": float(np.median(aucs))}


def summarise(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> dict:
    return {"jobs": int(mask.sum()), "mean_predicted": float(p[mask].mean()), "observed": float(y[mask].mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--model", default=str(ROOT / "model" / "model.bin"))
    parser.add_argument("--output", default=str(ROOT / "monitoring"))
    args = parser.parse_args()

    with open(args.model, "rb") as f_in:
        artifact = pickle.load(f_in)
    jobs = F.build_job_table(F.load_raw(args.data_dir))
    data = F.add_calendar(F.add_history_features(jobs, jobs))
    rows = F.modelling_rows(data)
    X = F.make_feature_frame(rows)
    y = rows["failed"].to_numpy().astype(int)
    week = rows["week"].to_numpy()
    users = rows["user"].to_numpy()
    p = artifact["pipeline"].predict_proba(X)[:, 1]
    normal = week == NORMAL_WEEK
    yn, pn, un = y[normal], p[normal], users[normal]

    # 1. uncertainty
    tests = np.isin(week, F.TEST_WEEKS)
    uncertainty = {"week_7_auc": P.metric_interval(P.auc, yn, pn, un),
                   "all_test_auc": P.metric_interval(P.auc, y[tests], p[tests], users[tests]),
                   "week_7_brier": P.metric_interval(P.brier, yn, pn, un)}

    # 2. calibration, and whether recalibrating on the validation weeks repairs it
    largest = rows["user"].value_counts().index[0]
    high = pn >= HIGH
    _, oof_y, oof_p = T.cross_validate(X, y, week)          # out-of-fold predictions of weeks 2 to 5
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(oof_p, oof_y)
    pn_iso = isotonic.predict(pn)
    base_rate = float(yn.mean())
    calibration = {
        "bins": calibration_table(yn, pn),
        "from_0.7_to_0.9": summarise(yn, pn, (pn >= 0.7) & (pn < 0.9)),
        "from_0.9": summarise(yn, pn, pn >= 0.9),
        "from_0.7": {**summarise(yn, pn, high), "share_of_largest_user": float((un[high] == largest).mean()),
                     "largest_user_failure_rate_in_week": float(yn[un == largest].mean()),
                     "largest_user_observed_here": float(yn[high & (un == largest)].mean()),
                     "other_users_observed_here": float(yn[high & (un != largest)].mean())},
        "brier": P.brier(yn, pn), "brier_constant_week_rate": base_rate * (1 - base_rate),
        "isotonic_fitted_on_validation_weeks": {
            "brier": P.brier(yn, pn_iso),
            "from_0.7_of_the_original_scores": {"mean_predicted": float(pn_iso[high].mean()), "observed": float(yn[high].mean())}},
    }

    # 3. ranking inside users
    ranking = {"overall_auc": P.auc(yn, pn), "within_user": within_user_auc(yn, pn, un)}

    # 4. jobs outside the evaluation
    period = data[data["week"] >= 0]
    unlabelled = period["failed"].isna()
    per_week = unlabelled.groupby(period["week"]).mean()
    coverage = {"jobs_in_modelling_period": int(len(period)), "without_final_status": int(unlabelled.sum()),
                "share": float(unlabelled.mean()), "share_per_week_min": float(per_week.min()),
                "share_per_week_max": float(per_week.max()),
                "incomplete_request": int(((period["request_incomplete"] == 1) & ~unlabelled).sum())}

    result = {"model_trained_at": artifact["metadata"]["trained_at"], "normal_week": NORMAL_WEEK,
              "jobs_in_normal_week": int(normal.sum()), "uncertainty": uncertainty, "calibration": calibration,
              "ranking": ranking, "coverage": coverage}
    output = Path(args.output)
    (output / "diagnostics_report.json").write_text(json.dumps(result, indent=2) + "\n")
    text = to_markdown(result)
    (output / "diagnostics_report.md").write_text(text)
    print(text)


def to_markdown(r: dict) -> str:
    u, c, k, v = r["uncertainty"], r["calibration"], r["ranking"], r["coverage"]
    rng = lambda m, d=3: f"{m['value']:.{d}f} (95% interval {m['low']:.{d}f} to {m['high']:.{d}f})"  # noqa: E731
    lines = [
        "# Diagnostics of the committed model",
        "",
        f"Written by `monitoring/diagnostics.py`. Normal test week: week {r['normal_week']}, {r['jobs_in_normal_week']:,} jobs.",
        "",
        "## 1. How sure is one week's number?",
        "",
        f"Intervals from resampling whole users ({u['week_7_auc']['users']} users in week 7, {u['week_7_auc']['resamples']} resamples).",
        "",
        f"* ROC AUC, normal test week: {rng(u['week_7_auc'])}",
        f"* ROC AUC, both test weeks: {rng(u['all_test_auc'])}",
        f"* Brier score, normal test week: {rng(u['week_7_brier'])}",
        "",
        "## 2. Calibration on the normal test week, fixed bins",
        "",
        "| Predicted probability | Jobs | Mean predicted | Observed failure rate |",
        "|---|---|---|---|",
    ]
    for b in c["bins"]:
        if b["jobs"]:
            lines.append(f"| {b['from']:.1f} to {b['to']:.1f} | {b['jobs']:,} | {b['mean_predicted']:.2f} | {b['observed']:.2f} |")
    h, iso = c["from_0.7"], c["isotonic_fitted_on_validation_weeks"]
    lines += [
        "",
        f"* 0.7 and above: {h['jobs']:,} jobs, mean predicted {h['mean_predicted']:.2f}, observed {h['observed']:.2f}. "
        f"{h['share_of_largest_user']:.0%} of them belong to the largest user, whose failure rate in this week is "
        f"{h['largest_user_failure_rate_in_week']:.0%}; among these high-score jobs {h['largest_user_observed_here']:.0%} of "
        f"the largest user's and {h['other_users_observed_here']:.0%} of the other users' jobs failed.",
        f"* 0.7 to 0.9: {c['from_0.7_to_0.9']['jobs']:,} jobs, observed {c['from_0.7_to_0.9']['observed']:.2f}. "
        f"0.9 and above: {c['from_0.9']['jobs']:,} jobs, observed {c['from_0.9']['observed']:.2f}.",
        f"* Brier score {c['brier']:.4f}; always predicting the week's own failure rate gives {c['brier_constant_week_rate']:.4f}.",
        f"* Isotonic recalibration fitted on the out-of-fold predictions of the validation weeks: Brier {iso['brier']:.4f}; "
        f"the same jobs (0.7 and above before) then get a mean of {iso['from_0.7_of_the_original_scores']['mean_predicted']:.2f} "
        f"against {iso['from_0.7_of_the_original_scores']['observed']:.2f} observed.",
        "",
        "## 3. Ranking inside one user",
        "",
        f"* Overall AUC of the week: {k['overall_auc']:.3f}",
        f"* AUC inside each user ({k['within_user']['users']} users with at least {k['within_user']['min_jobs']} jobs and both outcomes, "
        f"{k['within_user']['jobs']:,} jobs): mean {k['within_user']['mean']:.3f}, median {k['within_user']['median']:.3f}, "
        f"weighted by jobs {k['within_user']['weighted_by_jobs']:.3f}",
        "",
        "## 4. Jobs the model was never evaluated on",
        "",
        f"* {v['without_final_status']:,} of {v['jobs_in_modelling_period']:,} jobs in the modelling period ({v['share']:.1%}; "
        f"{v['share_per_week_min']:.1%} to {v['share_per_week_max']:.1%} per week) have no final status and are left out.",
        f"* {v['incomplete_request']:,} jobs with a final status are left out because their request was not fully recorded.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
