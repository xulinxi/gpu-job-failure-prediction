"""Tests of the drift measures (monitoring/drift.py), the quality gate on the saved model and the
release gate that compares a new model with the deployed one (monitoring/release_gate.py).

None of them needs the raw trace: the drift functions are checked on small made-up samples
with known answers, and the gate reads the metrics that train.py saved.
"""

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import features as F
from monitoring import drift as D
from monitoring import release_gate as G

ROOT = Path(__file__).resolve().parent.parent
METRICS = json.loads((ROOT / "model" / "metrics.json").read_text())

# Quality gate: the lowest values a model may have and still be committed. They sit a little
# below what the committed model reaches (0.9126, 0.8541, 0.8897, Brier 0.1091), so a retrained
# model that is clearly worse fails CI, and normal run-to-run noise does not.
FLOORS = {"cv_mean_auc": 0.90, "week_7_auc": 0.84, "without_largest_user_auc": 0.875}
MAX_BRIER_WEEK_7 = 0.12


# ----------------------------------------------------------------------------- drift measures

def test_psi_is_zero_for_identical_shares_and_matches_a_hand_calculation():
    assert D.psi_from_shares([0.5, 0.5], [0.5, 0.5]) == 0
    expected = (0.7 - 0.5) * math.log(0.7 / 0.5) + (0.3 - 0.5) * math.log(0.3 / 0.5)
    assert D.psi_from_shares([0.5, 0.5], [0.7, 0.3]) == pytest.approx(expected)
    assert D.psi_from_shares([0.5, 0.5], [0.7, 0.3]) == pytest.approx(D.psi_from_shares([0.7, 0.3], [0.5, 0.5]))


def test_psi_stays_finite_when_a_bin_is_empty():
    value = D.psi_from_shares([1.0, 0.0], [0.5, 0.5])
    assert np.isfinite(value) and value > D.ALERT


def test_numeric_psi_is_small_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 20_000)
    assert D.numeric_psi(reference, rng.normal(0, 1, 20_000)) < 0.01
    assert D.numeric_psi(reference, rng.normal(1.5, 1, 20_000)) > D.ALERT
    assert D.level(0.05) == "stable" and D.level(0.1) == "watch" and D.level(0.25) == "alert"


def test_bins_cope_with_a_feature_that_is_mostly_zero_and_with_values_outside_the_reference():
    reference = np.array([0.0] * 90 + [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    edges = D.numeric_edges(reference)
    assert edges[0] == -np.inf and edges[-1] == np.inf and len(np.unique(edges)) == len(edges)
    shares = D.shares(reference, edges)
    assert shares.sum() == pytest.approx(1.0) and shares[0] == pytest.approx(0.9)
    far_outside = D.shares(np.array([-5.0, 1e9]), edges)
    assert far_outside[0] == 0.5 and far_outside[-1] == 0.5
    with pytest.raises(ValueError):
        D.shares(np.array([]), edges)


def test_categorical_psi_counts_new_categories_as_a_shift():
    reference = pd.Series(["a"] * 50 + ["b"] * 50)
    assert D.categorical_psi(reference, pd.Series(["b"] * 50 + ["a"] * 50)) == pytest.approx(0)
    assert D.categorical_psi(reference, pd.Series(["a"] * 50 + ["never-seen"] * 50)) > D.ALERT


def test_weekly_report_flags_the_week_that_differs():
    """Three look-alike weeks and one week with a shifted feature, more failures and higher scores."""
    rng = np.random.default_rng(7)
    n = 2_000
    frames, labels, scores, weeks = [], [], [], []
    for week in range(4):
        shifted = week == 3
        X = pd.DataFrame({name: rng.exponential(1.0, n) for name in F.NUMERIC_FEATURES})
        for name in F.CATEGORICAL_FEATURES:
            X[name] = rng.choice(["a", "b"], n)
        if shifted:
            X["gpu_req"] = X["gpu_req"] + 5
        y = (rng.random(n) < (0.6 if shifted else 0.2)).astype(int)
        p = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.1, n) + (0.2 if shifted else 0), 0, 1)
        frames.append(X); labels.append(y); scores.append(p); weeks.append(np.full(n, week))
    report = D.weekly_report(pd.concat(frames, ignore_index=True), np.concatenate(labels), np.concatenate(weeks),
                             np.concatenate(scores), threshold=0.5, fn_cost=5.0, reference_weeks=[0, 1, 2])
    assert [w["week"] for w in report] == [0, 1, 2, 3]
    assert [w["role"] for w in report] == ["training"] * 3 + ["unseen"]
    for calm in report[:3]:
        assert calm["score_level"] == "stable" and calm["features_on_alert"] == []
    odd = report[3]
    assert odd["score_level"] == "alert" and odd["features_on_alert"] == ["gpu_req"]
    assert odd["largest_feature_psi"][0]["feature"] == "gpu_req"
    assert odd["failure_rate_change"] > 0.3
    assert set(odd["feature_psi"]) == set(F.ALL_FEATURES)
    text = D.to_markdown(report, [0, 1, 2], 0.5)
    assert "| 3 | unseen |" in text and "`gpu_req`" in text


@pytest.mark.documented
def test_the_committed_drift_report_belongs_to_the_committed_model():
    report = json.loads((ROOT / "monitoring" / "drift_report.json").read_text())
    assert report["threshold"] == METRICS["threshold"]
    first, last = METRICS["train_weeks"]
    assert report["reference_weeks"] == list(range(first, last + 1))
    by_week = {w["week"]: w for w in report["weeks"]}
    assert sum(by_week[w]["jobs"] for w in METRICS["test_weeks"]) == METRICS["test"]["all_test_jobs"]["jobs"]
    # the unseen weeks are scored by the same model, so the report must repeat the saved test metrics
    assert by_week[7]["auc"] == pytest.approx(METRICS["test"]["week_7_normal"]["auc"], abs=1e-9)
    assert by_week[6]["auc"] == pytest.approx(METRICS["test"]["week_6_burst"]["auc"], abs=1e-9)
    assert by_week[7]["cost_per_1000"] == pytest.approx(METRICS["test"]["week_7_normal"]["cost_per_1000"], abs=1e-6)


# ------------------------------------------------------------------------------- quality gate

def test_quality_gate_the_saved_model_is_not_worse_than_the_floors():
    """Model regression test: a retrained model whose saved metrics fall below the floors fails."""
    assert METRICS["cross_validation"]["mean_auc"] >= FLOORS["cv_mean_auc"]
    assert METRICS["test"]["week_7_normal"]["auc"] >= FLOORS["week_7_auc"]
    assert METRICS["test"]["without_largest_user"]["auc"] >= FLOORS["without_largest_user_auc"]
    assert METRICS["test"]["week_7_normal"]["brier"] <= MAX_BRIER_WEEK_7
    assert all(fold["auc"] >= 0.85 for fold in METRICS["cross_validation"]["folds"])


def test_quality_gate_the_threshold_beats_both_trivial_policies_on_every_test_slice():
    assert 0.05 <= METRICS["threshold"] <= 0.5
    for name, slice_metrics in METRICS["test"].items():
        assert slice_metrics["cost_per_1000"] < slice_metrics["cost_per_1000_flag_nothing"], name
        assert slice_metrics["cost_per_1000"] < slice_metrics["cost_per_1000_flag_everything"], name


def test_quality_gate_metrics_file_and_model_file_describe_the_same_model():
    """metrics.json is what a reviewer reads; model.bin is what is served. They must not drift apart."""
    with open(ROOT / "model" / "model.bin", "rb") as f_in:
        metadata = pickle.load(f_in)["metadata"]
    for key in ("threshold", "trained_at", "train_jobs", "features", "cross_validation", "test"):
        assert metadata[key] == METRICS[key], key


# ------------------------------------------------------------------- scheduled drift check

def small_report(score_psi_of_last_week: float, features_on_alert: list[str]) -> list[dict]:
    week = {"jobs": 1000, "failure_rate": 0.2, "failure_rate_change": 0.0, "score_psi": 0.01, "score_level": "stable",
            "features_on_alert": []}
    return [dict(week, week=0), dict(week, week=1, score_psi=0.9, score_level="alert"),
            dict(week, week=2, score_psi=score_psi_of_last_week, score_level=D.level(score_psi_of_last_week),
                 features_on_alert=features_on_alert)]


def test_drift_check_looks_at_the_newest_week_and_fails_only_on_a_score_alert():
    ok, message = D.check_week(small_report(0.03, []))
    assert ok and "week 2" in message and "drift check passed" in message
    ok, message = D.check_week(small_report(0.03, ["gpu_req", "inst_num"]))      # features alone only warn
    assert ok and "warning: 2 feature(s)" in message and "gpu_req, inst_num" in message
    ok, message = D.check_week(small_report(0.4, []))
    assert not ok and "DRIFT ALERT" in message


def test_drift_check_of_a_named_week():
    assert not D.check_week(small_report(0.03, []), week=1)[0]
    assert D.check_week(small_report(0.4, []), week=0)[0]
    with pytest.raises(ValueError):
        D.check_week(small_report(0.03, []), week=9)


def test_drift_check_on_the_committed_report_passes_for_week_7_and_fails_for_the_burst_week():
    report = json.loads((ROOT / "monitoring" / "drift_report.json").read_text())["weeks"]
    assert D.check_week(report)[0]
    assert not D.check_week(report, week=6)[0]


# ------------------------------------------------------------------------------ release gate

def changed(path: tuple[str, ...], delta: float) -> dict:
    """A copy of the committed metrics with one number moved by delta."""
    candidate = json.loads(json.dumps(METRICS))
    node = candidate
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] += delta
    return candidate


def test_release_gate_allows_a_model_equal_to_the_deployed_one():
    results = G.compare(METRICS, METRICS)
    assert G.released(results) and len(results) == len(G.CHECKS) + len(G.MUST_MATCH)
    assert "RELEASE ALLOWED" in G.to_markdown(results, METRICS, METRICS)


@pytest.mark.parametrize("name, path, better, tolerance", G.CHECKS)
def test_release_gate_tolerance_on_every_measure(name, path, better, tolerance):
    worse = -1 if better == "higher" else 1
    assert G.released(G.compare(changed(path, worse * tolerance * 0.5), METRICS)), "small loss is tolerated"
    blocked = G.compare(changed(path, worse * tolerance * 1.5), METRICS)
    assert not G.released(blocked)
    assert [r["check"] for r in blocked if not r["passed"]] == [name]
    assert G.released(G.compare(changed(path, -worse * tolerance * 20), METRICS)), "a better model always passes"


def test_release_gate_blocks_models_that_cannot_be_compared():
    other_weeks = dict(METRICS, test_weeks=[5, 6])
    assert not G.released(G.compare(other_weeks, METRICS))
    no_test = {key: value for key, value in METRICS.items() if key != "test"}
    assert not G.released(G.compare(no_test, METRICS))
    not_a_number = changed(("test", "week_7_normal", "auc"), float("nan"))
    assert not G.released(G.compare(not_a_number, METRICS))


def test_release_gate_command_line_exit_code_and_report(tmp_path, monkeypatch):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(METRICS))
    bad.write_text(json.dumps(changed(("test", "week_7_normal", "auc"), -0.05)))
    monkeypatch.setattr("sys.argv", ["release_gate.py", "--candidate", str(good), "--report", str(tmp_path / "r.md")])
    assert G.main() == 0 and "RELEASE ALLOWED" in (tmp_path / "r.md").read_text()
    monkeypatch.setattr("sys.argv", ["release_gate.py", "--candidate", str(bad), "--report", str(tmp_path / "r.md")])
    assert G.main() == 1
    report = (tmp_path / "r.md").read_text()
    assert "RELEASE BLOCKED" in report and "**FAIL**" in report


# ---- same model or a new one: what the automatic deployment acts on ----

def test_decision_same_model_despite_numerical_noise():
    assert G.decision(METRICS, METRICS) == "same"
    noisy = changed(("test", "week_7_normal", "auc"), 1e-5)       # other hardware moves the last digits
    noisy["trained_at"] = "another day"
    assert G.decision(noisy, METRICS) == "same"


def test_decision_release_for_a_new_model_that_is_not_worse():
    assert G.decision(changed(("test", "week_7_normal", "auc"), 0.02), METRICS) == "release"
    assert G.decision(changed(("test", "week_7_normal", "auc"), -0.005), METRICS) == "release"   # inside the tolerance
    more_data = json.loads(json.dumps(METRICS))
    more_data["train_jobs"] += 1000
    assert G.decision(more_data, METRICS) == "release"


def test_decision_blocked_for_a_worse_model_and_written_by_the_command_line(tmp_path, monkeypatch):
    worse = changed(("test", "week_7_normal", "auc"), -0.05)
    assert G.decision(worse, METRICS) == "blocked"
    path, out = tmp_path / "metrics.json", tmp_path / "decision.txt"
    path.write_text(json.dumps(worse))
    monkeypatch.setattr("sys.argv", ["release_gate.py", "--candidate", str(path), "--decision-file", str(out)])
    assert G.main() == 1 and out.read_text() == "blocked\n"


# ---- week-by-week replay of the update policies ----

from monitoring import replay as R  # noqa: E402


def test_replay_decision_rule():
    same = dict(serving_auc=0.90, candidate_auc=0.90, serving_brier=0.10, candidate_brier=0.10)
    assert R.decide(**same, score_psi=0.02) == "replace"
    assert R.decide(**(same | {"candidate_auc": 0.895}), score_psi=0.02) == "replace"      # inside the tolerance
    assert R.decide(**(same | {"candidate_auc": 0.88}), score_psi=0.02) == "keep"
    assert R.decide(**(same | {"candidate_brier": 0.11}), score_psi=0.02) == "keep"
    assert R.decide(**(same | {"candidate_auc": float("nan")}), score_psi=0.02) == "keep"
    # drift beyond the alert level stops the automatic decision, whatever the candidate looks like
    assert R.decide(**(same | {"candidate_auc": 0.99}), score_psi=R.STOP_PSI) == "stop"
    assert R.decide(**(same | {"candidate_auc": 0.99}), score_psi=0.9, use_stop=False) == "replace"


def test_replay_capture_is_the_share_of_failures_in_the_top_of_the_ranking():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 1, 0, 0])
    score = np.array([.9, .8, .7, .1, .1, .1, .1, .6, .1, .1])
    assert R.capture(y, score, 0.10) == pytest.approx(1 / 3)
    assert R.capture(y, score, 0.20) == pytest.approx(1 / 3)
    assert R.capture(y, score, 0.40) == pytest.approx(1.0)
    assert R.capture(y, -score, 0.10) == 0.0


def test_replay_only_uses_what_was_known_at_the_time():
    rows = pd.DataFrame({"week": [0, 0, 1, 1, 2], "start_time": [0.0, 10.0, 100.0, 110.0, 200.0],
                         "known_at": [5.0, 150.0, 105.0, 250.0, 205.0], "failed": [0, 1, 0, 1, 0]})
    replay = R.Replay.__new__(R.Replay)
    replay.week, replay.start, replay.known_at = (rows[c].to_numpy() for c in ("week", "start_time", "known_at"))
    assert replay.end_of(0) == 100.0 and replay.end_of(1) == 200.0
    assert replay.train_mask(0, 0).tolist() == [True, False, False, False, False]    # second outcome not known yet
    assert replay.train_mask(0, 1).tolist() == [True, True, False, False, False]
    assert replay.train_mask(1, 1).tolist() == [True, True, True, False, False]


def test_the_committed_replay_report_is_complete_and_consistent():
    report = json.loads((ROOT / "monitoring" / "replay_report.json").read_text())
    assert [d["end_of_week"] for d in report["decisions"]] == list(R.DECISION_WEEKS)
    assert [w["week"] for w in report["weeks"]] == [k + 1 for k in R.DECISION_WEEKS]
    for d in report["decisions"]:
        for policy, use_stop in (("gated", True), ("gated_no_stop", False)):
            g = d[policy]
            assert g["decision"] == R.decide(g["serving_auc"], g["candidate_auc"], g["serving_brier"],
                                             g["candidate_brier"], g["score_psi"], use_stop)
    for w in report["weeks"]:
        assert set(w["policies"]) == set(R.POLICIES)
        assert w["policies"]["never"]["trained_on"] == list(R.FIRST_TRAIN_WEEKS)
        assert w["policies"]["always"]["trained_on"] == [0, w["week"] - 1]
        for m in w["policies"].values():
            assert 0.5 < m["auc"] <= 1 and 0 <= m["capture_5"] <= m["capture_10"] <= m["capture_20"] <= 1
    text = (ROOT / "monitoring" / "replay_report.md").read_text()
    assert "Never retrain" in text and "**stop**" in text
