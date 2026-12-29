"""Tests of the uncertainty and diagnostics code (monitoring/paired.py, paired_gate.py, diagnostics.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

from monitoring import diagnostics as DG
from monitoring import paired as P
from monitoring import paired_gate as PG
from monitoring import release_gate as G

ROOT = Path(__file__).resolve().parent.parent
METRICS = json.loads((ROOT / "model" / "metrics.json").read_text())


def make_week(seed=0, users=60, jobs_per_user=40):
    """Users with their own failure rate; a good score, a slightly noisier one and a useless one."""
    rng = np.random.default_rng(seed)
    user = np.repeat(np.arange(users), jobs_per_user)
    rate = np.repeat(rng.uniform(0.05, 0.7, users), jobs_per_user)
    signal = rng.normal(0, 1, len(user))
    y = (rng.uniform(size=len(user)) < 1 / (1 + np.exp(-(np.log(rate / (1 - rate)) + signal)))).astype(int)
    good = 1 / (1 + np.exp(-(np.log(rate / (1 - rate)) + signal)))
    useless = rng.uniform(size=len(user))
    return y, good, useless, user


def test_resamples_take_whole_users():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    for index in P.user_resamples(groups, resamples=20):
        drawn = groups[index]
        for name, size in (("a", 2), ("b", 1), ("c", 3)):
            assert (drawn == name).sum() % size == 0      # a user comes with all jobs, possibly several times
    first = [i.tolist() for i in P.user_resamples(groups, resamples=3, seed=5)]
    assert first == [i.tolist() for i in P.user_resamples(groups, resamples=3, seed=5)], "reproducible"


def test_interval_contains_the_value_and_is_wider_than_for_independent_jobs():
    y, good, _, user = make_week()
    by_user = P.metric_interval(P.auc, y, good, user, resamples=200)
    by_job = P.metric_interval(P.auc, y, good, np.arange(len(y)), resamples=200)
    assert by_user["low"] <= by_user["value"] <= by_user["high"]
    assert (by_user["high"] - by_user["low"]) > (by_job["high"] - by_job["low"])


def test_paired_difference_verdicts():
    y, good, useless, user = make_week()
    worse = P.paired_difference(P.auc, P.auc, y, useless, good, user, True, margin=0.002, resamples=100)
    assert worse["verdict"] == "worse" and worse["high"] < 0
    better = P.paired_difference(P.auc, P.auc, y, good, useless, user, True, margin=0.002, resamples=100)
    assert better["verdict"] == "better"
    same = P.paired_difference(P.auc, P.auc, y, good, good, user, True, margin=0.002, resamples=100)
    assert same["verdict"] == "no relevant difference" and same["difference"] == 0
    # lower is better for the Brier score
    assert P.paired_difference(P.brier, P.brier, y, useless, good, user, False, margin=0.001, resamples=100)["verdict"] == "worse"


def test_a_tiny_but_consistent_difference_is_not_worse_because_of_the_margin():
    y, good, _, user = make_week()
    nudged = np.clip(good - 1e-7 * y, 0, 1)                 # worse in every resample, by nothing that matters
    tiny = P.paired_difference(P.brier, P.brier, y, nudged, good, user, False, margin=0.0, resamples=100)
    assert tiny["verdict"] == "worse", "without a margin a negligible difference blocks"
    assert P.paired_difference(P.brier, P.brier, y, nudged, good, user, False, margin=0.001, resamples=100)["verdict"] \
        == "no relevant difference"


class Scores:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([1 - self.p, self.p])


def model(p, threshold=0.16):
    return {"pipeline": Scores(p), "threshold": threshold, "metadata": {"fn_cost": 5.0}}


def test_paired_gate_blocks_a_worse_model_and_passes_the_same_model():
    y, good, useless, user = make_week()
    assert PG.compare_models(model(good), model(good), None, y, user, resamples=100)["passed"]
    blocked = PG.compare_models(model(useless), model(good), None, y, user, resamples=100)
    assert not blocked["passed"] and "auc" in blocked["worse_on"]
    assert "BLOCKED" in PG.to_markdown(blocked)
    improved = PG.compare_models(model(good), model(useless), None, y, user, resamples=100)
    assert improved["passed"] and improved["measures"]["auc"]["verdict"] == "better"


def test_release_gate_follows_the_paired_result_instead_of_the_fixed_tolerances():
    y, good, useless, user = make_week()
    paired_bad = PG.compare_models(model(useless), model(good), None, y, user, resamples=100)
    paired_ok = PG.compare_models(model(good), model(good), None, y, user, resamples=100)
    # a candidate whose metrics file looks 0.02 worse: blocked by the tolerance, but not by a clean paired result
    candidate = json.loads(json.dumps(METRICS))
    candidate["test"]["week_7_normal"]["auc"] -= 0.02
    assert G.decision(candidate, METRICS) == "blocked"
    assert G.decision(candidate, METRICS, paired_ok) == "release"
    assert G.decision(METRICS, METRICS, paired_ok) == "same"
    assert G.decision(METRICS, METRICS, paired_bad) == "blocked"
    different_setup = json.loads(json.dumps(METRICS))
    different_setup["fn_cost"] = 9.0
    assert G.decision(different_setup, METRICS, paired_ok) == "blocked", "the setup must still match"


def test_calibration_table_fixed_bins():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.05, 0.05, 0.95, 0.95, 1.0, 0.95])
    table = DG.calibration_table(y, p)
    assert len(table) == 10 and sum(b["jobs"] for b in table) == 6
    assert table[0] == {"from": 0.0, "to": 0.1, "jobs": 2, "mean_predicted": pytest.approx(0.05), "observed": 0.0}
    assert table[9]["jobs"] == 4 and table[9]["observed"] == pytest.approx(0.75)
    assert table[5]["jobs"] == 0 and table[5]["observed"] is None


def test_within_user_auc_can_be_far_below_the_overall_auc():
    # two users: the score separates the users perfectly and says nothing inside a user
    rng = np.random.default_rng(3)
    user = np.repeat(["calm", "failing"], 200)
    y = np.concatenate([rng.uniform(size=200) < 0.1, rng.uniform(size=200) < 0.9]).astype(int)
    p = np.concatenate([np.full(200, 0.1), np.full(200, 0.9)]) + rng.normal(0, 1e-3, 400)
    inside = DG.within_user_auc(y, p, user)
    assert P.auc(y, p) > 0.85 and inside["users"] == 2 and abs(inside["mean"] - 0.5) < 0.15


def test_the_committed_diagnostics_belong_to_the_committed_model():
    report = json.loads((ROOT / "monitoring" / "diagnostics_report.json").read_text())
    assert report["model_trained_at"] == METRICS["trained_at"]
    week = METRICS["test"]["week_7_normal"]
    assert report["jobs_in_normal_week"] == week["jobs"]
    auc = report["uncertainty"]["week_7_auc"]
    assert auc["value"] == pytest.approx(week["auc"], abs=1e-9) and auc["low"] < auc["value"] < auc["high"]
    assert report["calibration"]["brier"] == pytest.approx(week["brier"], abs=1e-9)
    assert sum(b["jobs"] for b in report["calibration"]["bins"]) == week["jobs"]
    assert report["ranking"]["within_user"]["mean"] < report["ranking"]["overall_auc"]
    text = (ROOT / "monitoring" / "diagnostics_report.md").read_text()
    assert "Calibration on the normal test week" in text and "Ranking inside one user" in text
