"""Can the quality of the model be watched before the outcomes are known?

    uv run python monitoring/label_free.py        # needs the raw trace, about 30 seconds

The live service never learns whether a job failed, so its accuracy cannot be measured directly
(README, section 11). A known way around it is confidence-based performance estimation (CBPE,
the method in the open-source library NannyML): if the probabilities are calibrated, they already
say how often the model is right. A job scored 0.8 is a failure with probability 0.8, so the
expected AUC of a week can be computed from the scores alone.

This script implements that estimate (about 20 lines, no new dependency) and checks it the only
honest way: on past weeks, where the outcomes ARE known. For each week w from 3 to 7 a model is
trained on weeks 0..w-2, its probabilities are calibrated on week w-1 (isotonic regression), and
week w is estimated without looking at its outcomes. Then the real numbers are compared.

The method has one documented assumption: no concept drift (the relation between features and
outcome stays the same). This trace breaks it in week 6, which makes it a useful test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "monitoring"))

import features as F  # noqa: E402
import train as T  # noqa: E402
import paired as P  # noqa: E402

WEEKS = (3, 4, 5, 6, 7)


def estimated_auc(score: np.ndarray, probability: np.ndarray) -> float:
    """Expected ROC AUC of `score` when each job fails with its (calibrated) `probability`.

    AUC is the chance that a failing job is scored above a succeeding one. Without outcomes,
    every pair (i, j) counts with the weight p_i * (1 - p_j); pairs with equal scores count half.
    """
    order = np.argsort(score, kind="stable")
    s, p = score[order], probability[order]
    q = 1.0 - p
    _, start, count = np.unique(s, return_index=True, return_counts=True)
    q_group = np.add.reduceat(q, start)                     # weight of "succeeds" per distinct score
    p_group = np.add.reduceat(p, start)
    below = np.cumsum(q_group) - q_group                    # succeeding weight with a lower score
    wins = (p_group * (below + 0.5 * q_group)).sum()
    return float(wins / (p.sum() * q.sum()))


def estimate_week(model, calibrator, X) -> dict:
    score = model.predict_proba(X)[:, 1]
    probability = calibrator.predict(score)
    return {"score": score, "estimated_auc": estimated_auc(score, probability),
            "estimated_failure_rate": float(probability.mean())}


def run(X, y, week) -> list[dict]:
    rows = []
    for w in WEEKS:
        model = T.make_model().fit(X[week <= w - 2], y[week <= w - 2])
        reference = week == w - 1
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
            model.predict_proba(X[reference])[:, 1], y[reference])
        current = week == w
        estimate = estimate_week(model, calibrator, X[current])
        rows.append({"week": int(w), "jobs": int(current.sum()),
                     "estimated_auc": estimate["estimated_auc"], "real_auc": P.auc(y[current], estimate["score"]),
                     "estimated_failure_rate": estimate["estimated_failure_rate"],
                     "real_failure_rate": float(y[current].mean())})
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = ["# Estimating the model's quality without outcomes (CBPE), checked on past weeks", "",
             "Written by `monitoring/label_free.py`. Model trained on weeks 0..w-2, calibrated on week w-1, "
             "week w estimated from the scores alone and then compared with what really happened.", "",
             "| Week | Jobs | AUC estimated without outcomes | Real AUC | Error | Failure rate estimated | Real failure rate |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['week']} | {r['jobs']:,} | {r['estimated_auc']:.3f} | {r['real_auc']:.3f} "
                     f"| {r['estimated_auc'] - r['real_auc']:+.3f} | {r['estimated_failure_rate']:.1%} "
                     f"| {r['real_failure_rate']:.1%} |")
    error = np.array([r["estimated_auc"] - r["real_auc"] for r in rows])
    lines += ["", f"Mean absolute error of the estimated AUC: {np.abs(error).mean():.3f} "
                  f"(largest: {np.abs(error).max():.3f})."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--output", default=str(ROOT / "monitoring"))
    args = parser.parse_args()
    jobs = F.build_job_table(F.load_raw(args.data_dir))
    data = F.modelling_rows(F.add_calendar(F.add_history_features(jobs, jobs)))
    rows = run(F.make_feature_frame(data), data["failed"].to_numpy().astype(int), data["week"].to_numpy())
    output = Path(args.output)
    (output / "label_free_report.json").write_text(json.dumps({"weeks": rows}, indent=2) + "\n")
    text = to_markdown(rows)
    (output / "label_free_report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
