"""Simulated A/B test: would checking the jobs the model picks prevent more failures than
checking the jobs the current rule picks?

    uv run python monitoring/ab_test.py            # needs the raw trace, about a minute

THIS IS A SIMULATION. The trace records what happened to every job when nobody intervened. It
does not record what a pre-flight check would have changed. So the effect of a check is an
assumption, stated as a parameter: a check prevents a share EFFECT of the failures among the
checked jobs (0.5 by default, 0.25 and 1.0 for sensitivity). Everything else is real data.

What a simulation is good for is the part of an A/B test that goes wrong in practice, the design:

* Policy A (control): check the 10% of jobs with the highest recent failure rate of their job
  group (the single-feature rule). Policy B (treatment): check the 10% the model scores highest.
  Same budget in both arms, so the cost of checking is equal and only the benefit differs.
* Metric, fixed before running: failures NOT prevented per 1,000 jobs (lower is better).
* Decision rule, fixed before running: ship B if the 95% interval of B minus A is below zero.
* Unit of randomisation: the USER. A user who learns that jobs get checked changes how they
  submit, and jobs of one user fail together, so jobs are not independent units.

Because the simulation knows the outcome of both policies for every job, the true difference is
known. That makes it possible to measure what a real test cannot: how often the test finds the
truth (power), how often it raises a false alarm when A is compared with A, and what the largest
user (29.5% of the jobs) does to both.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402

BUDGET = 0.10                       # share of the jobs that gets a check, in both arms
EFFECTS = (0.25, 0.5, 1.0)          # assumed share of the checked failures that a check prevents
EFFECT = 0.5
RULE_FEATURE = "group_fail_rate_7d"
NORMAL_WEEK, BURST_WEEK = 7, 6
SPLITS = 1000                       # random assignments of users to the two arms
Z = 1.96
SEED = 1


def checked(score: np.ndarray, budget: float, tie_break: np.ndarray) -> np.ndarray:
    """True for the `budget` share of jobs with the highest score (ties broken by a fixed random order)."""
    k = int(round(budget * len(score)))
    order = np.lexsort((tie_break, -score))
    flag = np.zeros(len(score), dtype=bool)
    flag[order[:k]] = True
    return flag


def remaining_per_1000(failed: np.ndarray, flag: np.ndarray, effect: float) -> float:
    """Failures that still happen per 1,000 jobs when the flagged jobs are checked."""
    return 1000.0 * (failed.sum() - effect * (failed & flag).sum()) / len(failed)


def ratio_and_variance(x: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """A ratio of sums over units (sum x / sum n) and its variance by linearisation.

    Units are users (or jobs): each contributes x remaining failures and n jobs. Treating the
    units, not the jobs, as independent is what makes the interval honest for clustered data.
    """
    r = x.sum() / n.sum()
    units = len(x)
    return float(r), float(units / (units - 1) * ((x - r * n) ** 2).sum() / n.sum() ** 2)


def by_unit(values: np.ndarray, unit: np.ndarray, units: int) -> np.ndarray:
    return np.bincount(unit, weights=values, minlength=units)


def one_test(failed, score_a, score_b, unit, units, in_b, tie_break, effect, budget=BUDGET) -> dict:
    """One A/B test: units with in_b get policy B, the others policy A. Each arm ranks its own jobs."""
    out = {}
    for arm, score, members in (("a", score_a, ~in_b), ("b", score_b, in_b)):
        rows = members[unit]
        flag = checked(score[rows], budget, tie_break[rows])
        left = failed[rows] - effect * (failed[rows] & flag)
        ids = unit[rows]
        present = np.flatnonzero(np.bincount(ids, minlength=units))
        x = by_unit(left, ids, units)[present]
        n = by_unit(np.ones(rows.sum()), ids, units)[present]
        out[arm] = ratio_and_variance(x, n)
    diff = 1000.0 * (out["b"][0] - out["a"][0])
    se = 1000.0 * float(np.sqrt(out["a"][1] + out["b"][1]))
    result = {"difference": diff, "low": diff - Z * se, "high": diff + Z * se}

    # Shadow comparison inside the treatment arm: the same jobs, ranked by A as well. A is not
    # executed there, it only says which jobs it WOULD have checked. Whether those jobs failed is
    # observed either way (assuming a check that prevents a failure also records that it found
    # one), so both policies are judged on identical jobs and the users' base failure rate cancels.
    rows = in_b[unit]
    y, ids = failed[rows], unit[rows]
    gain = effect * ((y & checked(score_a[rows], budget, tie_break[rows])).astype(float)
                     - (y & checked(score_b[rows], budget, tie_break[rows])))
    present = np.flatnonzero(np.bincount(ids, minlength=units))
    d, var = ratio_and_variance(by_unit(gain, ids, units)[present], by_unit(np.ones(rows.sum()), ids, units)[present])
    result["shadow"] = {"difference": 1000.0 * d, "low": 1000.0 * (d - Z * var ** 0.5), "high": 1000.0 * (d + Z * var ** 0.5)}
    return result


def many_tests(failed, score_a, score_b, unit, units, effect, splits=SPLITS, seed=SEED, budget=BUDGET) -> dict:
    """Repeat the test over many random assignments and summarise what it concludes."""
    rng = np.random.default_rng(seed)
    tie_break = rng.random(len(failed))
    truth = (remaining_per_1000(failed, checked(score_b, budget, tie_break), effect)
             - remaining_per_1000(failed, checked(score_a, budget, tie_break), effect))
    results = [one_test(failed, score_a, score_b, unit, units, rng.random(units) < 0.5, tie_break, effect, budget)
               for _ in range(splits)]
    summary = summarise_tests(results, truth)
    summary["shadow"] = summarise_tests([r["shadow"] for r in results], truth)
    return summary


def summarise_tests(results: list[dict], truth: float) -> dict:
    diff = np.array([r["difference"] for r in results])
    low = np.array([r["low"] for r in results])
    high = np.array([r["high"] for r in results])
    return {"true_difference": float(truth), "mean_estimate": float(diff.mean()), "sd_of_estimate": float(diff.std()),
            "estimate_5th_to_95th": [float(np.quantile(diff, 0.05)), float(np.quantile(diff, 0.95))],
            "ships_b": float((high < 0).mean()), "says_b_is_worse": float((low > 0).mean()),
            "interval_contains_truth": float(((low <= truth) & (truth <= high)).mean()),
            "wrong_sign": float((np.sign(diff) != np.sign(truth)).mean()) if truth else None,
            "mean_half_width": float(((high - low) / 2).mean())}


def scenario(failed, rule, model, users, effect=EFFECT, splits=SPLITS) -> dict:
    """A/B and A/A, randomised by user and by job, for one set of jobs."""
    user_id = np.unique(users, return_inverse=True)[1]
    job_id = np.arange(len(failed))
    n_users = int(user_id.max()) + 1
    return {
        "jobs": int(len(failed)), "users": n_users, "failure_rate": float(failed.mean()),
        "largest_user_share": float(np.bincount(user_id).max() / len(failed)),
        "by_user": many_tests(failed, rule, model, user_id, n_users, effect, splits),
        "aa_by_user": many_tests(failed, rule, rule, user_id, n_users, effect, splits),
        "by_job": many_tests(failed, rule, model, job_id, len(failed), effect, max(splits // 10, 20)),
        "aa_by_job": many_tests(failed, rule, rule, job_id, len(failed), effect, max(splits // 10, 20)),
    }


def weeks_needed(result: dict, power_z: float = 0.84) -> float:
    """Weeks of traffic like this one until the user-randomised test finds the true difference
    four times out of five (two-sided 5% test). Assumes weeks are independent, which is generous."""
    needed_sd = abs(result["true_difference"]) / (Z + power_z)
    return float((result["sd_of_estimate"] / needed_sd) ** 2) if needed_sd else float("inf")


def to_markdown(r: dict) -> str:
    def line(name, s):
        return (f"| {name} | {s['true_difference']:+.1f} | {s['estimate_5th_to_95th'][0]:+.1f} to {s['estimate_5th_to_95th'][1]:+.1f} "
                f"| {s['mean_half_width']:.1f} | {s['ships_b']:.0%} | {s['says_b_is_worse']:.0%} | {s['interval_contains_truth']:.0%} |")

    head = ["| Test | True difference | Estimates (5th to 95th percentile) | Half-width of the 95% interval | Ships B | Says B is worse | Interval contains the truth |",
            "|---|---|---|---|---|---|---|"]
    lines = ["# Simulated A/B test: model against rule for choosing the jobs to check", "",
             "Written by `monitoring/ab_test.py`. **A simulation**: the effect of a check is assumed "
             f"(a check prevents {r['effect']:.0%} of the failures among checked jobs unless stated otherwise); the jobs, "
             "the outcomes and both rankings are real.", "",
             f"Both arms check {r['budget']:.0%} of their jobs. Metric: failures not prevented per 1,000 jobs, B minus A "
             f"(negative = the model is better). Each row repeats the test over {r['splits']:,} random assignments "
             "(a tenth of that when randomising jobs).", ""]
    for key, title in (("normal_week", f"Normal week (week {NORMAL_WEEK})"),
                       ("normal_week_without_largest_user", "Normal week without the largest user"),
                       ("burst_week", f"Burst week (week {BURST_WEEK})")):
        s = r[key]
        lines += [f"## {title}", "",
                  f"{s['jobs']:,} jobs of {s['users']:,} users, failure rate {s['failure_rate']:.1%}, the largest user "
                  f"submits {s['largest_user_share']:.1%} of them.", ""] + head
        weeks = f"about {s['weeks_needed']:,.0f}" if s["weeks_needed"] < 1000 else "more than 1,000"
        lines += [line("A/B, randomised by user", s["by_user"]), line("A/A, randomised by user", s["aa_by_user"]),
                  line("A/B by user, with A in shadow on the same jobs", s["by_user"]["shadow"]),
                  line("A/B, randomised by job", s["by_job"]), line("A/A, randomised by job", s["aa_by_job"]), "",
                  f"Weeks like this one until the plain user-randomised test finds the difference four times out of five: "
                  f"{weeks}.", ""]
    lines += ["## How to read the rows", "",
              "* The true difference ranks all jobs of the week together. In a test each arm ranks its own jobs, so "
              "when one user holds much of the traffic the arm with and the arm without that user have different "
              "true effects. That is why the shadow estimates of the burst week spread from the truth to far below it.",
              "* The shadow row compares which jobs the two policies pick, on the same jobs. The effect of a check is "
              "plugged in there, not measured, so this row needs no experiment and says nothing about whether checks "
              "work or whether users react. Only the comparison between the arms can measure that.", "",
              "## Sensitivity to the assumed effect of a check (normal week, randomised by user)", "",
              "| Assumed effect | True difference | Plain test ships B | Weeks the plain test needs | With A in shadow: ships B |",
              "|---|---|---|---|---|"]
    for effect, s in r["sensitivity"].items():
        lines.append(f"| {float(effect):.0%} | {s['true_difference']:+.1f} | {s['ships_b']:.0%} | {s['weeks_needed']:.0f} "
                     f"| {s['ships_b_with_shadow']:.0%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--model", default=str(ROOT / "model" / "model.bin"))
    parser.add_argument("--output", default=str(ROOT / "monitoring"))
    parser.add_argument("--splits", type=int, default=SPLITS)
    args = parser.parse_args()

    with open(args.model, "rb") as f_in:
        artifact = pickle.load(f_in)
    jobs = F.build_job_table(F.load_raw(args.data_dir))
    rows = F.modelling_rows(F.add_calendar(F.add_history_features(jobs, jobs)))
    X = F.make_feature_frame(rows)
    failed = rows["failed"].to_numpy().astype(bool)
    week = rows["week"].to_numpy()
    users = rows["user"].to_numpy()
    model = artifact["pipeline"].predict_proba(X)[:, 1]
    rule = rows[RULE_FEATURE].to_numpy()
    largest = rows["user"].value_counts().index[0]

    def run(mask, effect=EFFECT):
        s = scenario(failed[mask], rule[mask], model[mask], users[mask], effect, args.splits)
        s["weeks_needed"] = weeks_needed(s["by_user"])
        return s

    normal = week == NORMAL_WEEK
    result = {"simulation": True, "budget": BUDGET, "effect": EFFECT, "splits": args.splits,
              "model_trained_at": artifact["metadata"]["trained_at"],
              "normal_week": run(normal), "normal_week_without_largest_user": run(normal & (users != largest)),
              "burst_week": run(week == BURST_WEEK), "sensitivity": {}}
    for effect in EFFECTS:
        s = result["normal_week"] if effect == EFFECT else run(normal, effect)
        result["sensitivity"][str(effect)] = {"true_difference": s["by_user"]["true_difference"],
                                              "ships_b": s["by_user"]["ships_b"], "weeks_needed": s["weeks_needed"],
                                              "ships_b_with_shadow": s["by_user"]["shadow"]["ships_b"]}
    output = Path(args.output)
    (output / "ab_test_report.json").write_text(json.dumps(result, indent=2) + "\n")
    text = to_markdown(result)
    (output / "ab_test_report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
