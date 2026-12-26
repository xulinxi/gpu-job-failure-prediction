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


def test_outcome_is_never_known_before_the_job_was_submitted():
    known = F.outcome_known_at([100.0, 100.0, 100.0], [50.0, 150.0, 100.0], [1.0, 0.0, 0.0])
    assert list(known) == [100.0, 150.0, 100.0]   # an end time before the start is moved to the start


def test_an_unlabelled_job_is_never_known_even_with_an_end_time():
    known = F.outcome_known_at([0.0, 0.0], [900.0, 900.0], [np.nan, 0.0])   # "Running" with an end time, success
    assert np.isnan(known[0]) and known[1] == 900.0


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
    assert at["user_fail_rate_7d"] == pytest.approx(2 / 7)   # (1 failure + 5 * 0.2) / (2 known + 5): pins the prior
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



def test_request_history_uses_the_training_encoding_for_stale_outcomes():
    tasks = [{"task_name": "worker", "inst_num": 1, "plan_cpu": 600.0, "plan_mem": 29.3, "plan_gpu": 50.0}]
    stale = F.features_for_request(tasks, None, None, {"user_hours_since_known": 400.0, "user_last_failed": 1.0,
                                                       "group_hours_since_known": 2.0, "group_last_failed": 1.0})
    assert stale.loc[0, "user_hours_since_known"] == 168 and stale.loc[0, "user_last_failed"] == F.PRIOR_FAIL_RATE
    assert stale.loc[0, "group_hours_since_known"] == 2 and stale.loc[0, "group_last_failed"] == 1


# --------------------------------------------------------------------------------------
# The self-join used in training: every job is a query and an event at the same time
# --------------------------------------------------------------------------------------

def self_join(rows, shuffle_seed=None):
    """Jobs given as (user, group, start, end, failed), joined with themselves as train.py does."""
    jobs = pd.DataFrame(rows, columns=["user", "group", "start_time", "end_time", "failed"])
    jobs["known_at"] = F.outcome_known_at(jobs["start_time"], jobs["end_time"], jobs["failed"])
    queries = jobs
    if shuffle_seed is not None:
        queries = jobs.sample(frac=1.0, random_state=shuffle_seed)
        queries.index = [f"row-{i}" for i in queries.index]
    return jobs, F.add_history_features(queries, jobs)


def test_a_job_whose_end_time_is_before_its_start_does_not_see_its_own_outcome():
    h = F.HOUR
    _, out = self_join([("u", "g", 10 * h, 9 * h, 1.0),      # broken record: ends an hour before it starts
                        ("u", "g", 11 * h, 11.5 * h, 0.0)])
    assert out.loc[0, "user_known_7d"] == 0 and out.loc[0, "group_known_7d"] == 0
    assert out.loc[0, "user_last_failed"] == F.PRIOR_FAIL_RATE
    assert out.loc[1, "user_known_7d"] == 1 and out.loc[1, "user_last_failed"] == 1   # known to later jobs
    assert out.loc[1, "user_hours_since_known"] == pytest.approx(1.0)


def test_jobs_submitted_in_the_same_second_and_outcomes_known_right_now():
    T, lag = 1000.0, F.FAIL_LAG_S
    _, out = self_join([
        ("u", "g", T, T + 60, 0.0),              # 0: succeeds, known at T+60
        ("u", "g", T, T + 60, 1.0),              # 1: fails, known at T+60
        ("u", "g", T, np.nan, 1.0),              # 2: fails without an end time, known at T + 3 h
        ("u", "g", T + 60, T + 120, 0.0),        # 3: submitted in the second jobs 0 and 1 become known
        ("u", "g", T + 61, T + 120, 0.0),        # 4
        ("u", "g", T + lag, T + lag + 900, 0.0),      # 5: submitted in the second job 2 becomes known
        ("u", "g", T + lag + 1, T + lag + 900, 0.0),  # 6
    ])
    assert list(out["user_sub_7d"]) == [0, 0, 0, 3, 4, 5, 6]      # same-second jobs do not see each other
    assert list(out["user_known_7d"]) == [0, 0, 0, 0, 2, 4, 5]    # an outcome known "now" is not used yet
    assert list(out["group_known_7d"]) == list(out["user_known_7d"])
    assert out.loc[4, "user_fail_rate_7d"] == pytest.approx(rate(1, 2))
    assert out.loc[6, "user_fail_rate_7d"] == pytest.approx(rate(2, 5))
    assert out.loc[6, "user_last_failed"] == 1 and out.loc[6, "user_hours_since_known"] == pytest.approx(1 / F.HOUR)


def test_window_edges_are_exclusive():
    """An event exactly 1 hour / 1 day / 7 days before the submission is outside the window."""
    Q = 10 * F.DAY
    offsets = [F.HOUR, F.HOUR - 1, F.DAY, F.DAY - 1, 7 * F.DAY, 7 * F.DAY - 1]
    rows = [("u", "g", Q - offset, np.nan, np.nan) for offset in offsets] + [("u", "g", Q, np.nan, np.nan)]
    _, out = self_join(rows)
    at_q = out.iloc[-1]
    assert (at_q["user_sub_1h"], at_q["user_sub_1d"], at_q["user_sub_7d"], at_q["group_sub_7d"]) == (1, 3, 5, 5)

    events = pd.DataFrame({"user": "u", "group": "g", "start_time": [0.0, 1.0], "failed": [1.0, 1.0],
                           "known_at": [Q - 7 * F.DAY, Q - F.DAY]})

    def at(t):
        return F.add_history_features(pd.DataFrame({"user": ["u"], "group": ["g"], "start_time": [t]}), events).iloc[0]

    assert at(Q)["user_known_1d"] == 0 and at(Q)["user_known_7d"] == 1          # both sit exactly on an edge
    assert at(Q - 1)["user_known_1d"] == 1 and at(Q - 1)["user_known_7d"] == 2
    week_later = at(Q + 6 * F.DAY)                                              # newest outcome is exactly 7 days old
    assert week_later["user_known_7d"] == 0 and week_later["user_last_failed"] == F.PRIOR_FAIL_RATE
    assert week_later["user_hours_since_known"] == 168
    assert at(Q + 6 * F.DAY - 1)["user_last_failed"] == 1


def random_trace(n=400, seed=7):
    """Three users and five groups on a coarse time grid, so that ties and exact window edges occur."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, 12 * 48, n) * 1800.0                   # half-hour grid over 12 days
    failed = rng.choice([0.0, 1.0, np.nan], n, p=[0.6, 0.3, 0.1])
    duration = rng.choice([-3600.0, 0.0, 1800.0, 3600.0, 86400.0, 7 * 86400.0], n)   # -1 h: ends before it starts
    end = np.where(np.isnan(failed) | (rng.random(n) < 0.3), np.nan, start + duration)
    end = np.where((failed == 0.0) & np.isnan(end), start + duration, end)   # a success always has an end time
    return [(f"u{u}", f"g{g}", s, e, f) for u, g, s, e, f in
            zip(rng.integers(0, 3, n), rng.integers(0, 5, n), start, end, failed)]


def slow_history(jobs, row, entity, windows):
    """Literal definition of the history features of one job, computed from all other jobs (known_at as given)."""
    t = row["start_time"]
    same = jobs[(jobs[entity] == row[entity]) & (jobs.index != row.name)]
    out = {}
    for name, width in windows.items():
        out[f"{entity}_sub_{name}"] = int(((same["start_time"] < t) & (same["start_time"] > t - width)).sum())
        if name == "1h":
            continue
        seen = same[(same["known_at"] < t) & (same["known_at"] > t - width)]
        out[f"{entity}_known_{name}"] = len(seen)
        out[f"{entity}_fail_rate_{name}"] = rate(seen["failed"].sum(), len(seen))
    known = same[same["known_at"] < t]
    newest = known["known_at"].max() if len(known) else np.nan
    recent = len(known) > 0 and t - newest < F.LONG_WINDOW_S
    out[f"{entity}_hours_since_known"] = (t - newest) / F.HOUR if recent else F.LONG_WINDOW_S / F.HOUR
    labels = set(known.loc[known["known_at"] == newest, "failed"]) if recent else {F.PRIOR_FAIL_RATE}
    out[f"{entity}_last_failed"] = labels.pop() if len(labels) == 1 else None    # None: tie with both labels
    return out


def test_history_matches_a_literal_implementation_on_a_random_trace():
    jobs, fast = self_join(random_trace())
    user_windows = {"1h": F.BURST_WINDOW_S, "1d": F.SHORT_WINDOW_S, "7d": F.LONG_WINDOW_S}
    compared, ties = 0, 0
    for i, row in jobs.iterrows():
        expected = {**slow_history(jobs, row, "user", user_windows),
                    **slow_history(jobs, row, "group", {"7d": F.LONG_WINDOW_S})}
        assert set(expected) == set(F.HISTORY_NUMERIC)
        for name, value in expected.items():
            if value is None:        # outcomes with different labels became known in the same second:
                ties += 1            # which one is "the last" depends on the row order, so it is not pinned
                continue
            assert fast.loc[i, name] == pytest.approx(value), (i, name)
            compared += 1
    assert compared > 5000 and ties < 200


def test_the_order_and_the_index_of_the_queries_do_not_matter():
    jobs, in_order = self_join(random_trace(n=150, seed=3))
    _, shuffled = self_join(random_trace(n=150, seed=3), shuffle_seed=11)
    assert list(shuffled.index) != [f"row-{i}" for i in range(len(jobs))]       # really shuffled
    back = shuffled.loc[[f"row-{i}" for i in range(len(jobs))], F.HISTORY_NUMERIC].reset_index(drop=True)
    pd.testing.assert_frame_equal(back, in_order[F.HISTORY_NUMERIC])


def test_job_table_labels_known_at_and_placeholder_groups():
    job = pd.DataFrame([("j2", "i2", "u1", "Failed", 150.0, np.nan),       # the raw table is not in submission order
                        ("j1", "i1", "u1", "Terminated", 100.0, 200.0),
                        ("j3", "i3", "u2", "Running", 160.0, 170.0),       # no final outcome, but an end time
                        ("j4", "i4", "u2", "Waiting", np.nan, np.nan)],    # never started
                       columns=F.RAW_COLUMNS["pai_job_table"])
    task = pd.DataFrame([(name, "worker", 1, "x", 0.0, 0.0, 100.0, 4.0, np.nan, np.nan)
                         for name in ("j1", "j2", "j3", "j4")], columns=F.RAW_COLUMNS["pai_task_table"])
    tag = pd.DataFrame([("i1", "u1", "T4", "g1", "bert")], columns=F.RAW_COLUMNS["pai_group_tag_table"])
    raw = {"pai_job_table": job, "pai_task_table": task, "pai_group_tag_table": tag}
    jobs = F.build_job_table(raw).set_index("job_name")

    assert list(jobs.index) == ["j1", "j2", "j3"]                          # sorted by submission, "Waiting" is dropped
    assert jobs.loc["j1", "failed"] == 0 and jobs.loc["j2", "failed"] == 1 and np.isnan(jobs.loc["j3", "failed"])
    assert jobs.loc["j1", "known_at"] == 200 and jobs.loc["j2", "known_at"] == 150 + F.FAIL_LAG_S
    assert np.isnan(jobs.loc["j3", "known_at"])                            # an unlabelled job is never "known"
    assert list(jobs["group"]) == ["g1", "nogroup-j2", "nogroup-j3"]       # jobs without a tag share no history
    assert jobs.loc["j2", "gpu_type_spec"] == "none" and jobs.loc["j2", "workload"] == "none"


def test_calendar_weeks_and_modelling_rows():
    day = np.array([0, 12, 13, 19, 20, 68])
    data = F.add_calendar(pd.DataFrame({"start_time": 5_000.0 + day * F.DAY,
                                        "failed": [0.0, 1.0, 0.0, np.nan, 1.0, 1.0],
                                        "request_incomplete": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]}))
    assert list(data["day"]) == list(day)
    assert list(data["week"]) == [-1, -1, 0, 0, 1, 7]            # modelling starts on day 13, weeks of 7 days
    # left out: the two history-only days, the job without an outcome and the job with an incomplete request
    assert list(F.modelling_rows(data).index) == [2, 5]


def test_snapshot_keeps_only_recently_active_users_and_real_groups():
    day, h = F.DAY, F.HOUR
    events = pd.DataFrame(
        [("gone", "g-gone", 0.0, h, 1.0),                              # last seen 10 days before the snapshot
         ("late", "g-late", 1 * day, 5 * day, 1.0),                    # submitted long ago, outcome known 5 days ago
         ("new", "nogroup-job-3", 9 * day, 9 * day + h, 0.0),          # a job without a group tag
         ("new", "g-new", 9 * day + h, 9 * day + 2 * h, 0.0)],
        columns=["user", "group", "start_time", "end_time", "failed"])
    events["known_at"] = F.outcome_known_at(events["start_time"], events["end_time"], events["failed"])
    snapshot = F.build_history_snapshot(events, as_of=10 * day)
    assert set(snapshot["user"]) == {"late", "new"}
    assert set(snapshot["group"]) == {"g-late", "g-new"}
    assert snapshot["user"]["late"]["user_known_7d"] == 1 and snapshot["user"]["late"]["user_sub_7d"] == 0
