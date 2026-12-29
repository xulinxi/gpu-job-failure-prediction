"""The simulated A/B test (monitoring/ab_test.py) on made-up jobs with a known answer."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "monitoring"))
import ab_test as AB  # noqa: E402


def made_up(users=300, jobs_per_user=40, seed=3, whale=0):
    """Users with their own failure rate; a good score (sees the job's risk) and a weak one."""
    rng = np.random.default_rng(seed)
    sizes = np.full(users, jobs_per_user)
    sizes[0] += whale
    unit = np.repeat(np.arange(users), sizes)
    user_rate = rng.beta(1, 4, users)[unit]
    risk = np.clip(user_rate + rng.normal(0, 0.15, len(unit)), 0.01, 0.99)
    failed = rng.random(len(unit)) < risk
    good = risk + rng.normal(0, 0.05, len(unit))
    weak = user_rate + rng.normal(0, 0.3, len(unit))
    return failed, weak, good, unit, users


def test_checked_takes_exactly_the_budget_and_the_highest_scores():
    score = np.array([0.1, 0.9, 0.5, 0.9, 0.2, 0.3, 0.8, 0.0, 0.4, 0.6])
    flag = AB.checked(score, 0.3, np.arange(10.0))
    assert flag.sum() == 3 and set(np.flatnonzero(flag)) == {1, 3, 6}
    tied = AB.checked(np.ones(10), 0.2, np.arange(10.0)[::-1])
    assert set(np.flatnonzero(tied)) == {8, 9}, "ties follow the fixed tie-break order"


def test_remaining_failures_follow_the_assumed_effect():
    failed = np.array([True, True, False, False])
    flag = np.array([True, False, True, False])
    assert AB.remaining_per_1000(failed, flag, 0.0) == 500
    assert AB.remaining_per_1000(failed, flag, 1.0) == 250
    assert AB.remaining_per_1000(failed, flag, 0.5) == 375


def test_ratio_variance_grows_when_units_differ():
    n = np.full(50, 10.0)
    same = AB.ratio_and_variance(np.full(50, 2.0), n)
    mixed = AB.ratio_and_variance(np.r_[np.zeros(25), np.full(25, 4.0)], n)
    assert same == (0.2, 0.0) and mixed[0] == 0.2 and mixed[1] > 0


def test_a_against_a_has_no_true_difference_and_few_false_alarms():
    failed, weak, _, unit, users = made_up()
    result = AB.many_tests(failed, weak, weak, unit, users, effect=0.5, splits=300)
    assert result["true_difference"] == 0
    assert result["ships_b"] + result["says_b_is_worse"] < 0.10
    assert result["interval_contains_truth"] > 0.90


def test_the_better_score_is_better_and_the_estimate_is_unbiased():
    failed, weak, good, unit, users = made_up()
    result = AB.many_tests(failed, weak, good, unit, users, effect=0.5, splits=300)
    assert result["true_difference"] < 0, "the good score prevents more failures"
    assert abs(result["mean_estimate"] - result["true_difference"]) < 3 * result["sd_of_estimate"] / 300 ** 0.5 + 0.5
    assert result["interval_contains_truth"] > 0.85
    assert result["wrong_sign"] < 0.5


def test_the_shadow_comparison_is_far_more_precise_than_the_plain_test():
    failed, weak, good, unit, users = made_up()
    result = AB.many_tests(failed, weak, good, unit, users, effect=0.5, splits=200)
    assert result["shadow"]["mean_half_width"] < result["mean_half_width"] / 2
    assert result["shadow"]["ships_b"] > result["ships_b"]
    assert result["shadow"]["says_b_is_worse"] == 0


def test_one_very_large_user_breaks_the_plain_test():
    failed, weak, _, unit, users = made_up(whale=8000)
    with_whale = AB.many_tests(failed, weak, weak, unit, users, effect=0.5, splits=300)
    failed, weak, _, unit, users = made_up()
    without = AB.many_tests(failed, weak, weak, unit, users, effect=0.5, splits=300)
    assert with_whale["sd_of_estimate"] > 1.5 * without["sd_of_estimate"]
    assert with_whale["interval_contains_truth"] < without["interval_contains_truth"]


def test_a_larger_assumed_effect_needs_fewer_weeks():
    failed, weak, good, unit, users = made_up()
    small = AB.many_tests(failed, weak, good, unit, users, effect=0.25, splits=100)
    large = AB.many_tests(failed, weak, good, unit, users, effect=1.0, splits=100)
    assert abs(large["true_difference"]) == pytest.approx(4 * abs(small["true_difference"]))
    assert AB.weeks_needed(large) < AB.weeks_needed(small)


def test_the_committed_report_belongs_to_the_committed_model_and_says_simulation():
    report = json.loads((ROOT / "monitoring" / "ab_test_report.json").read_text())
    metrics = json.loads((ROOT / "model" / "metrics.json").read_text())
    assert report["simulation"] is True and report["model_trained_at"] == metrics["trained_at"]
    week = report["normal_week"]
    assert week["by_user"]["true_difference"] < 0 and week["aa_by_user"]["true_difference"] == 0
    assert week["by_user"]["shadow"]["ships_b"] > week["by_user"]["ships_b"]
    text = (ROOT / "monitoring" / "ab_test_report.md").read_text()
    assert "simulation" in text.lower() and "assumed" in text


# --- monitoring/label_free.py: quality estimated without outcomes ---------------------------

import label_free as LF  # noqa: E402
import paired as P  # noqa: E402


def test_estimated_auc_matches_the_real_auc_when_probabilities_are_calibrated():
    rng = np.random.default_rng(0)
    p = rng.beta(0.5, 2.0, 40_000)
    y = (rng.random(len(p)) < p).astype(int)
    assert abs(LF.estimated_auc(p, p) - P.auc(y, p)) < 0.01


def test_estimated_auc_of_a_useless_score_is_a_half_and_ties_count_half():
    p = np.full(1000, 0.3)
    assert LF.estimated_auc(np.arange(1000.0), p) == pytest.approx(0.5, abs=1e-9)
    assert LF.estimated_auc(np.ones(1000), p) == pytest.approx(0.5)
    # two jobs: the higher score is surely a failure, the lower surely a success
    assert LF.estimated_auc(np.array([0.2, 0.9]), np.array([0.0, 1.0])) == 1.0


def test_estimated_auc_is_fooled_when_the_world_changes():
    """The estimate only reads the scores: if outcomes stop following them, it cannot notice."""
    rng = np.random.default_rng(1)
    p = rng.beta(0.5, 2.0, 20_000)
    y_random = (rng.random(len(p)) < 0.3).astype(int)          # outcomes unrelated to the score
    assert LF.estimated_auc(p, p) - P.auc(y_random, p) > 0.2


def test_the_committed_label_free_report_has_every_week():
    report = json.loads((ROOT / "monitoring" / "label_free_report.json").read_text())
    assert [r["week"] for r in report["weeks"]] == list(LF.WEEKS)
    assert all(0.5 < r["estimated_auc"] < 1 and 0.5 < r["real_auc"] < 1 for r in report["weeks"])


# --- monitoring/live_metrics.py and deploy/monitoring.sh --------------------------------------

import live_metrics as LM  # noqa: E402


def test_live_metrics_summary_and_table():
    days = [{"day": "2026-12-28", "requests": 0.0, "client_errors": 0.0, "server_errors": 0.0,
             "p50_ms": None, "p95_ms": None, "max_ms": None},
            {"day": "2026-12-29", "requests": 40.0, "client_errors": 3.0, "server_errors": 1.0,
             "p50_ms": 210.0, "p95_ms": 5400.0, "max_ms": 6600.0}]
    total = LM.summarise(days)
    assert total == {"days_with_traffic": 1, "requests": 40, "server_errors": 1, "client_errors": 3,
                     "server_error_rate": 0.025, "slowest_ms": 6600.0}
    text = LM.to_markdown(days, "f", "2026-12-29")
    assert "| 2026-12-28 | 0 | 0 | 0 |  |  |  |" in text and "| 2026-12-29 | 40 | 3 | 1 | 210 | 5,400 | 6,600 |" in text
    assert "rate 2.50%" in text
    assert LM.summarise(days[:1])["server_error_rate"] is None


def test_monitoring_script_watches_what_the_caller_sees_and_teardown_removes_it():
    script = (ROOT / "deploy" / "monitoring.sh").read_text()
    for metric in ("Url5xxCount", "UrlRequestLatency", "UrlRequestCount", "Throttles"):
        assert metric in script
    assert script.count("--treat-missing-data notBreaching") == 3, "no traffic must not raise an alarm"
    assert "--extended-statistic p50" in script, "the latency alarm watches the median, not cold starts"
    teardown = (ROOT / "deploy" / "teardown.sh").read_text()
    for part in ("delete-alarms", "delete-dashboards", "sns delete-topic"):
        assert part in teardown
    for name in ("server-errors", "slow-answers", "throttled"):
        assert f'$APP_NAME-{name}' in script and f'$APP_NAME-{name}' in teardown
