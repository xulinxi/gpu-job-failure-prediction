"""Unit tests for the feature code shared by training and serving."""

import numpy as np
import pandas as pd
import pytest

import features as F


def make_tasks(rows):
    columns = ["job_name", "task_name", "inst_num", "plan_cpu", "plan_mem", "plan_gpu"]
    return pd.DataFrame(rows, columns=columns)


def test_summarize_tasks_units_and_roles():
    tasks = make_tasks([
        ("job-a", "worker", 4, 600, 29.0, 50),     # 4 x (6 cores, 29 GB, half a GPU)
        ("job-a", "ps", 2, 200, 10.0, np.nan),     # 2 x (2 cores, 10 GB, no GPU)
        ("job-b", "tensorflow", 1, 100, 4.0, 100),
    ])
    out = F.summarize_tasks(tasks).set_index("job_name")

    a = out.loc["job-a"]
    assert a["n_tasks"] == 2 and a["n_inst"] == 6
    assert a["cpu_req"] == pytest.approx(4 * 6 + 2 * 2)
    assert a["mem_req"] == pytest.approx(4 * 29 + 2 * 10)
    assert a["gpu_req"] == pytest.approx(4 * 0.5)
    assert a["max_plan_cpu"] == 6 and a["max_plan_mem"] == 29 and a["max_plan_gpu"] == 0.5
    assert a["uses_gpu"] == 1 and a["frac_gpu"] == 1
    assert a["roles"] == "ps+worker"                # sorted, joined with "+"
    assert a["request_incomplete"] == 0

    b = out.loc["job-b"]
    assert b["roles"] == "tensorflow" and b["gpu_req"] == 1 and b["frac_gpu"] == 0


def test_missing_gpu_means_no_gpu_but_missing_cpu_is_flagged():
    tasks = make_tasks([
        ("cpu-only", "ps", 1, 400, 8.0, np.nan),
        ("broken", "worker", 1, np.nan, np.nan, 100),
    ])
    out = F.summarize_tasks(tasks).set_index("job_name")
    assert out.loc["cpu-only", "uses_gpu"] == 0 and out.loc["cpu-only", "request_incomplete"] == 0
    assert out.loc["broken", "request_incomplete"] == 1
    assert "request_incomplete" not in F.ALL_FEATURES   # leaks the label, must never be a model input


def test_no_leaky_column_is_a_feature():
    assert not set(F.LEAKY_COLUMNS) & set(F.ALL_FEATURES)
    assert "gpu_type" not in F.ALL_FEATURES and "gpu_type_spec" in F.ALL_FEATURES


def test_outcome_known_at():
    start = [0.0, 0.0, 0.0, 0.0]
    end = [500.0, 700.0, np.nan, np.nan]
    failed = [0.0, 1.0, 1.0, np.nan]            # success, failure with end, failure without end, still running
    known = F.outcome_known_at(start, end, failed, fail_lag_s=3 * F.HOUR)
    assert known[0] == 500.0
    assert known[1] == 700.0
    assert known[2] == 3 * F.HOUR               # assumed to be known after the lag
    assert np.isnan(known[3])                   # outcome never known


def history_events():
    """One user, one group. Times in hours for readability."""
    h = F.HOUR
    rows = [
        # start, end,  failed
        (0.0,  0.5,    0.0),      # A: succeeds, known at 0.5 h
        (1.0,  np.nan, 1.0),      # B: fails, no end time -> known at 1 h + 3 h = 4 h
        (2.0,  2.2,    1.0),      # C: fails with an end time -> known at 2.2 h
        (3.0,  np.nan, np.nan),   # D: still running, outcome never known
    ]
    events = pd.DataFrame(rows, columns=["start_time", "end_time", "failed"])
    events[["start_time", "end_time"]] *= h
    events["user"], events["group"] = "u1", "g1"
    events["known_at"] = F.outcome_known_at(events["start_time"], events["end_time"], events["failed"])
    return events


def query(hours, user="u1", group="g1"):
    q = pd.DataFrame({"user": [user], "group": [group], "start_time": [hours * F.HOUR]})
    return F.add_history_features(q, history_events()).iloc[0]


def rate(failures, n):
    return (failures + F.PRIOR_STRENGTH * F.PRIOR_FAIL_RATE) / (n + F.PRIOR_STRENGTH)


def test_history_only_counts_outcomes_already_known():
    at = query(3.5)   # A known (success), C known (failure); B failed but is not known before 4 h
    assert at["user_sub_7d"] == 4                # A, B, C, D were all submitted before 3.5 h
    assert at["user_known_7d"] == 2
    assert at["user_fail_rate_7d"] == pytest.approx(rate(1, 2))
    assert at["user_last_failed"] == 1           # C is the most recent known outcome
    assert at["user_hours_since_known"] == pytest.approx(3.5 - 2.2)
    assert at["group_known_7d"] == 2 and at["group_sub_7d"] == 4


def test_failure_without_end_time_becomes_visible_after_the_lag():
    before, after = query(3.9), query(4.1)
    assert before["user_known_7d"] == 2 and after["user_known_7d"] == 3
    assert after["user_fail_rate_7d"] == pytest.approx(rate(2, 3))
    assert after["user_last_failed"] == 1 and after["user_hours_since_known"] == pytest.approx(0.1)


def test_a_job_never_sees_itself_or_the_future():
    at = query(1.0)   # exactly the submission time of B
    assert at["user_sub_7d"] == 1                # only A; B itself is not counted
    assert at["user_known_7d"] == 1 and at["user_last_failed"] == 0
    first = query(0.0)
    assert first["user_sub_7d"] == 0 and first["user_known_7d"] == 0
    assert first["user_fail_rate_7d"] == pytest.approx(F.PRIOR_FAIL_RATE)


def test_windows_expire():
    at = query(30.0)  # more than a day later: the 1-hour and 1-day windows are empty again
    assert at["user_sub_1h"] == 0 and at["user_sub_1d"] == 0 and at["user_known_1d"] == 0
    assert at["user_sub_7d"] == 4 and at["user_known_7d"] == 3
    much_later = query(24.0 * 8)
    assert much_later["user_sub_7d"] == 0 and much_later["user_known_7d"] == 0
    assert much_later["user_last_failed"] == pytest.approx(F.PRIOR_FAIL_RATE)
    assert much_later["user_hours_since_known"] == pytest.approx(F.LONG_WINDOW_S / F.HOUR)


def test_unknown_user_gets_the_default_history():
    at = query(3.5, user="nobody", group="nothing")
    assert {name: at[name] for name in F.HISTORY_NUMERIC} == pytest.approx(F.default_history())


def test_snapshot_matches_point_in_time_features():
    events = history_events()
    as_of = 5.0 * F.HOUR
    snapshot = F.build_history_snapshot(events, as_of)
    direct = query(5.0)
    for name, value in {**snapshot["user"]["u1"], **snapshot["group"]["g1"]}.items():
        assert value == pytest.approx(direct[name]), name


def test_features_for_request_matches_training_columns():
    tasks = [{"task_name": "worker", "inst_num": 2, "plan_cpu": 600.0, "plan_mem": 29.3, "plan_gpu": 100.0}]
    X = F.features_for_request(tasks, None, None, {"user_fail_rate_7d": 0.9, "not_a_feature": 1.0})
    assert list(X.columns) == F.ALL_FEATURES and len(X) == 1
    assert X.loc[0, "cpu_req"] == 12 and X.loc[0, "gpu_req"] == 2 and X.loc[0, "roles"] == "worker"
    assert X.loc[0, "gpu_type_spec"] == "none" and X.loc[0, "workload"] == "none"
    assert X.loc[0, "user_fail_rate_7d"] == 0.9
    assert X.loc[0, "group_fail_rate_7d"] == F.PRIOR_FAIL_RATE   # everything else falls back to the default
