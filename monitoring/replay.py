"""Replay the trace week by week: which update policy would have served the best model?

The scheduled retraining of this project always sees the same recording, so it can never
show a real decision. This script feeds the recording in one week at a time and lets three
policies decide, at the end of every week, which model serves the next week:

  never    keep the first model for ever
  always   retrain on everything known so far and deploy it, every week
  gated    what the release loop of this project does: train a candidate, compare it with the
           serving model on a week neither of them was trained on, and
             * stop    if the scores of that week have drifted beyond the alert level:
                       no automatic change, a person has to look (the serving model stays)
             * keep    if the candidate is worse than the serving model beyond the tolerance
             * replace otherwise
  gated, no stop   the same without the drift stop, to see what the stop costs or saves

Rules
  * The stop rule is the alert level the drift report already uses (score PSI >= 0.25); it was
    fixed before the results were looked at.
  * "Worse" is decided as in the release gate (monitoring/paired_gate.py): both models score the
    same jobs, users are resampled, and the candidate is worse only if the whole interval of the
    difference in AUC or Brier score is on the bad side by more than a small margin. The first
    version of this replay used fixed tolerances (AUC 0.01, Brier 0.005) instead; a review
    pointed out that they are inside the noise of one week. The four decisions are the same
    under both rules.
  * At the end of week k a model only sees what was known then: jobs of the weeks it trains on
    whose outcome was known before week k+1 began. History features are point-in-time already.
  * A candidate is judged on week k, so it is trained on the weeks before k; "always" has no such
    check and trains on week k as well. The gated policy therefore serves a model that is one
    week older. That is the price of checking before deploying.
  * Every policy is scored on the week it serves, with the final labels of that week.

Measures: ROC AUC, and what a reviewer with a fixed budget gets: the share of all failures
among the 5%, 10% and 20% of jobs with the highest risk. Two baselines without a model: random
order, and ranking by the recent failure rate of the job group alone.

Run (needs the raw trace, about one to two minutes):
    uv run python monitoring/replay.py

There are only four decision points in this trace, one of them the failure burst of week 6.
The result is an illustration of the method, not evidence that one policy is better in general.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402
import train as T  # noqa: E402
from monitoring import drift as D  # noqa: E402
from monitoring import paired as P  # noqa: E402
from monitoring.paired_gate import MARGIN  # noqa: E402

FIRST_TRAIN_WEEKS = (0, 1)        # the first model: trained on weeks 0 and 1
DECISION_WEEKS = (3, 4, 5, 6)     # at the end of each, decide which model serves the next week
STOP_PSI = D.ALERT                # 0.25
BUDGETS = (0.05, 0.10, 0.20)
POLICIES = ("never", "always", "gated", "gated_no_stop")
RULE_FEATURE = "group_fail_rate_7d"


def decide(auc_verdict: str, brier_verdict: str, score_psi: float, use_stop: bool = True) -> str:
    """stop, keep or replace, from the verdicts of the paired comparison and the drift of the week.

    Pure function, so the rule can be tested without data.
    """
    if use_stop and score_psi >= STOP_PSI:
        return "stop"
    return "keep" if "worse" in (auc_verdict, brier_verdict) else "replace"


def capture(y: np.ndarray, score: np.ndarray, budget: float) -> float:
    """Share of all failures among the `budget` share of jobs with the highest score."""
    n = max(1, int(round(len(y) * budget)))
    top = np.argsort(-score, kind="stable")[:n]
    return float(y[top].sum() / max(1, y.sum()))


def measure(y: np.ndarray, score: np.ndarray) -> dict:
    out = {"auc": float(roc_auc_score(y, score))}
    for budget in BUDGETS:
        out[f"capture_{int(budget * 100)}"] = capture(y, score, budget)
    return out


def score_psi(reference: np.ndarray, current: np.ndarray) -> float:
    return float(D.psi_from_shares(D.shares(reference, D.SCORE_EDGES), D.shares(current, D.SCORE_EDGES)))


class Replay:
    def __init__(self, rows: pd.DataFrame):
        self.rows = rows
        self.X = F.make_feature_frame(rows)
        self.y = rows["failed"].to_numpy().astype(int)
        self.week = rows["week"].to_numpy()
        self.users = rows["user"].to_numpy()
        self.known_at = rows["known_at"].to_numpy()
        self.start = rows["start_time"].to_numpy()
        self.models: dict[tuple[int, int], object] = {}

    def end_of(self, week: int) -> float:
        """Trace time at which `week` ends (the first second of the next week)."""
        later = self.start[self.week > week]
        return float(later.min()) if len(later) else float(self.start.max()) + 1.0

    def train_mask(self, last_week: int, as_of_week: int) -> np.ndarray:
        return (self.week <= last_week) & (self.known_at <= self.end_of(as_of_week))

    def model(self, last_week: int, as_of_week: int):
        """Model trained on weeks 0..last_week with the outcomes known at the end of as_of_week."""
        key = (last_week, as_of_week)
        if key not in self.models:
            mask = self.train_mask(last_week, as_of_week)
            self.models[key] = (T.make_model().fit(self.X[mask], self.y[mask]), int(mask.sum()))
        return self.models[key]

    def scores(self, key: tuple[int, int], mask: np.ndarray) -> np.ndarray:
        return self.model(*key)[0].predict_proba(self.X[mask])[:, 1]

    def run(self) -> dict:
        first = (max(FIRST_TRAIN_WEEKS), max(FIRST_TRAIN_WEEKS) + 1)
        serving = {policy: first for policy in POLICIES}
        decisions, weeks = [], []
        for k in DECISION_WEEKS:
            judged = (self.week == k) & (self.known_at <= self.end_of(k))     # what is known of week k
            candidate = (k - 1, k)
            entry = {"end_of_week": k, "serves_week": k + 1, "judged_jobs": int(judged.sum()),
                     "candidate_trained_on": [0, k - 1], "candidate_train_jobs": self.model(*candidate)[1]}
            y_judged = self.y[judged]
            p_candidate = self.scores(candidate, judged)
            for policy, use_stop in (("gated", True), ("gated_no_stop", False)):
                current = serving[policy]
                p_serving = self.scores(current, judged)
                psi = score_psi(self.scores(current, self.train_mask(*current)), p_serving)
                users = self.users[judged]
                auc = P.paired_difference(P.auc, P.auc, y_judged, p_candidate, p_serving, users, True, MARGIN["auc"])
                brier = P.paired_difference(P.brier, P.brier, y_judged, p_candidate, p_serving, users, False,
                                            MARGIN["brier"])
                verdict = decide(auc["verdict"], brier["verdict"], psi, use_stop)
                entry[policy] = {
                    "serving_trained_on": [0, current[0]], "decision": verdict, "score_psi": psi,
                    "serving_auc": auc["old"], "candidate_auc": auc["new"],
                    "auc_difference": {k: auc[k] for k in ("difference", "low", "high", "verdict")},
                    "serving_brier": brier["old"], "candidate_brier": brier["new"],
                    "brier_difference": {k: brier[k] for k in ("difference", "low", "high", "verdict")},
                }
                if verdict == "replace":
                    serving[policy] = candidate
            serving["always"] = (k, k)
            decisions.append(entry)

            served = self.week == k + 1
            y_served = self.y[served]
            row = {"week": k + 1, "jobs": int(served.sum()), "failure_rate": float(y_served.mean()), "policies": {}}
            for policy in POLICIES:
                row["policies"][policy] = {"trained_on": [0, serving[policy][0]],
                                           **measure(y_served, self.scores(serving[policy], served))}
            rule = self.rows[RULE_FEATURE].to_numpy()[served].astype(float)
            row["baselines"] = {
                "group_rule": measure(y_served, rule),
                "random": {"auc": 0.5, **{f"capture_{int(b * 100)}": b for b in BUDGETS}},
            }
            weeks.append(row)

        def mean(policy_or_baseline: str, key: str, exclude: int | None = None) -> float:
            values = [(w["policies"] | w["baselines"])[policy_or_baseline][key] for w in weeks if w["week"] != exclude]
            return float(np.mean(values))

        names = list(POLICIES) + ["group_rule", "random"]
        keys = ["auc"] + [f"capture_{int(b * 100)}" for b in BUDGETS]
        return {
            "first_model_trained_on": list(FIRST_TRAIN_WEEKS), "decision_weeks": list(DECISION_WEEKS),
            "rules": {"stop_score_psi": STOP_PSI, "margin": {"auc": MARGIN["auc"], "brier": MARGIN["brier"]}},
            "decisions": decisions, "weeks": weeks,
            "mean": {name: {key: mean(name, key) for key in keys} for name in names},
            "mean_without_week_6": {name: {key: mean(name, key, exclude=6) for key in keys} for name in names},
        }


LABEL = {"never": "Never retrain", "always": "Retrain every week", "gated": "Gated (release gate + drift stop)",
         "gated_no_stop": "Gated, no drift stop", "group_rule": "Rule: group's recent failure rate",
         "random": "Random order"}


def to_markdown(result: dict) -> str:
    lines = [
        "# Week-by-week replay of three update policies",
        "",
        "Written by `monitoring/replay.py`. The first model is trained on weeks "
        f"{result['first_model_trained_on'][0]} and {result['first_model_trained_on'][1]}; at the end of weeks "
        f"{', '.join(str(w) for w in result['decision_weeks'])} every policy decides which model serves the next week.",
        "Four decision points on one trace: an illustration of the method, not proof that a policy is better in general.",
        "",
        "## What the gated policy decided",
        "",
        "| End of week | Serving model (trained on weeks) | Score PSI of the week | AUC on the week: serving | candidate | Difference (95% interval, users resampled) | Decision | Without the drift stop |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in result["decisions"]:
        g, n = d["gated"], d["gated_no_stop"]
        lines.append(f"| {d['end_of_week']} | 0 to {g['serving_trained_on'][1]} | {g['score_psi']:.3f} | "
                     f"{g['serving_auc']:.3f} | {g['candidate_auc']:.3f} | {g['auc_difference']['difference']:+.4f} "
                     f"({g['auc_difference']['low']:+.4f} to {g['auc_difference']['high']:+.4f}) | "
                     f"**{g['decision']}** | {n['decision']} |")
    lines += ["", "## ROC AUC on the week each policy served", "",
              "| Policy | " + " | ".join(f"Week {w['week']}" for w in result["weeks"]) + " | Mean | Mean without week 6 |",
              "|---|" + "---|" * (len(result["weeks"]) + 2)]
    for name in LABEL:
        cells = [f"{(w['policies'] | w['baselines'])[name]['auc']:.3f}" for w in result["weeks"]]
        lines.append(f"| {LABEL[name]} | " + " | ".join(cells) +
                     f" | {result['mean'][name]['auc']:.3f} | {result['mean_without_week_6'][name]['auc']:.3f} |")
    for budget in BUDGETS:
        key = f"capture_{int(budget * 100)}"
        lines += ["", f"## Share of the week's failures among the {int(budget * 100)}% of jobs with the highest risk", "",
                  "| Policy | " + " | ".join(f"Week {w['week']}" for w in result["weeks"]) + " | Mean | Mean without week 6 |",
                  "|---|" + "---|" * (len(result["weeks"]) + 2)]
        for name in LABEL:
            cells = [f"{(w['policies'] | w['baselines'])[name][key]:.1%}" for w in result["weeks"]]
            lines.append(f"| {LABEL[name]} | " + " | ".join(cells) +
                         f" | {result['mean'][name][key]:.1%} | {result['mean_without_week_6'][name][key]:.1%} |")
    lines += ["", "## Which model each policy served", "",
              "| Policy | " + " | ".join(f"Week {w['week']}" for w in result["weeks"]) + " |",
              "|---|" + "---|" * len(result["weeks"])]
    for name in POLICIES:
        lines.append(f"| {LABEL[name]} | " +
                     " | ".join(f"weeks 0 to {w['policies'][name]['trained_on'][1]}" for w in result["weeks"]) + " |")
    lines += ["", "Jobs and failure rate of the served weeks: " +
              ", ".join(f"week {w['week']}: {w['jobs']:,} jobs, {w['failure_rate']:.1%} failed" for w in result["weeks"]) + ".",
              "", "The rule gives many jobs the same value; jobs with equal values are taken in the order of submission."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"), help="folder with the raw trace tables")
    parser.add_argument("--output", default=str(ROOT / "monitoring"), help="folder for replay_report.json and .md")
    args = parser.parse_args()

    jobs = F.build_job_table(F.load_raw(args.data_dir))
    rows = F.modelling_rows(F.add_calendar(F.add_history_features(jobs, jobs)))
    result = Replay(rows).run()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "replay_report.json").write_text(json.dumps(result, indent=2) + "\n")
    text = to_markdown(result)
    (output / "replay_report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
