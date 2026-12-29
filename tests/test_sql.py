"""The SQL analysis (sql/) must agree with the pandas code in features.py.

A small made-up trace is written to CSV files; both code paths read it. With the real trace in
data/raw the published numbers are checked as well (skipped where the trace is not downloaded).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import features as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sql"))
import run as S  # noqa: E402

DAY = 86400.0


def write_trace(folder: Path, seed: int = 7, jobs: int = 600) -> None:
    """A trace of 30 days: 12 users, statuses Terminated / Failed / Running, some without end time."""
    rng = np.random.default_rng(seed)
    start = np.sort(rng.uniform(1000.0, 30 * DAY, jobs))
    user = rng.choice([f"user{i:02d}" for i in range(12)], jobs, p=np.r_[0.4, np.full(11, 0.6 / 11)])
    status = rng.choice(["Terminated", "Failed", "Running"], jobs, p=[0.6, 0.3, 0.1])
    duration = rng.exponential(4 * 3600, jobs)
    end = np.where(status == "Running", np.nan, start + duration)
    end = np.where((status == "Failed") & (rng.uniform(size=jobs) < 0.8), np.nan, end)      # most failures: no end time
    job = pd.DataFrame({"job_name": [f"job{i:04d}" for i in range(jobs)], "inst_id": [f"inst{i:04d}" for i in range(jobs)],
                        "user": user, "status": status, "start_time": start, "end_time": end})
    never_started = pd.DataFrame({"job_name": ["waiting1"], "inst_id": ["instw"], "user": ["user00"],
                                  "status": ["Waiting"], "start_time": [np.nan], "end_time": [np.nan]})
    duplicate = job.iloc[[5]].assign(status="Failed")                                       # same name again: ignored
    pd.concat([job, never_started, duplicate]).to_csv(folder / "pai_job_table.csv", header=False, index=False)
    task = pd.DataFrame({"job_name": job["job_name"], "task_name": "worker", "inst_num": 1.0, "status": job["status"],
                         "start_time": start, "end_time": end, "plan_cpu": 600.0, "plan_mem": 29.3, "plan_gpu": 50.0,
                         "gpu_type": "T4"})
    task.to_csv(folder / "pai_task_table.csv", header=False, index=False)
    tag = pd.DataFrame({"inst_id": job["inst_id"], "user": user, "gpu_type_spec": rng.choice(["T4", ""], jobs),
                        "group": rng.choice([f"group{i}" for i in range(20)], jobs), "workload": rng.choice(["nlp", ""], jobs)})
    tag.iloc[::3].to_csv(folder / "pai_group_tag_table.csv", header=False, index=False)     # only some jobs have a tag


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trace")
    write_trace(folder)
    jobs = F.build_job_table(F.load_raw(folder))
    pandas = F.add_calendar(F.add_history_features(jobs, jobs)).set_index("job_name")
    return S.connect(folder), pandas


def test_the_job_table_is_the_same_in_sql_and_pandas(both):
    con, pandas = both
    sql = con.execute("SELECT * FROM jobs").df().set_index("job_name").loc[pandas.index]
    assert len(sql) == len(pandas) == 600, "the job that never started and the repeated name are gone"
    assert (sql["week"] == pandas["week"]).all() and (sql["day"] == pandas["day"]).all()
    assert (sql["week"] >= 0).any() and (sql["week"] == -1).any()
    np.testing.assert_array_equal(sql["failed"].astype(float).to_numpy(), pandas["failed"].to_numpy())
    np.testing.assert_allclose(sql["known_at"].astype(float).to_numpy(), pandas["known_at"].to_numpy())
    assert (sql["gpu_type_spec"] == pandas["gpu_type_spec"]).all() and (sql["workload"] == pandas["workload"]).all()


def test_the_point_in_time_feature_in_sql_equals_features_py(both):
    con, pandas = both
    sql = S.query(con, "07_point_in_time_feature", sample_every=1).set_index("job_name")
    expected = pandas.loc[sql.index]
    assert len(sql) == (pandas["week"] >= 0).sum()
    np.testing.assert_array_equal(sql["user_known_7d"].to_numpy(), expected["user_known_7d"].to_numpy())
    np.testing.assert_allclose(sql["user_fail_rate_7d"].to_numpy(), expected["user_fail_rate_7d"].to_numpy(), atol=1e-12)
    # the version without the point-in-time rule is a different feature: it sees outcomes too early
    assert not np.allclose(sql["leaky_fail_rate_7d"].to_numpy(), sql["user_fail_rate_7d"].to_numpy())


def test_every_query_runs_and_the_report_is_written(both):
    con, pandas = both
    results = S.run_all(con, sample_every=1)
    assert len(results) == len(list((ROOT / "sql" / "queries").glob("*.sql"))) >= 8
    period = pandas[pandas["week"] >= 0]
    coverage = results["01_coverage"].iloc[0]
    assert coverage["jobs_in_modelling_period"] == len(period)
    assert coverage["without_final_status"] == period["failed"].isna().sum()
    weekly = results["02_failure_rate_per_week"].set_index("week")["failure_rate_pct"]
    expected = (100 * period.dropna(subset=["failed"]).groupby("week")["failed"].mean()).round(1)
    np.testing.assert_allclose(weekly.to_numpy(), expected.to_numpy(), atol=0.051)
    top = results["03_largest_users"].iloc[0]
    assert top["jobs"] == period.dropna(subset=["failed"])["user"].value_counts().iloc[0]
    text = S.to_markdown(results)
    assert "## 07_point_in_time_feature" in text and "| week |" in text


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "pai_job_table.csv").exists(), reason="the trace is not downloaded")
def test_published_numbers_on_the_real_trace():
    con = S.connect(ROOT / "data" / "raw")
    coverage = S.query(con, "01_coverage").iloc[0]
    assert coverage["jobs_in_modelling_period"] == 968_259 and coverage["without_final_status"] == 57_591
    largest = S.query(con, "03_largest_users").iloc[0]
    assert 29.0 <= largest["pct_of_jobs"] <= 30.0


def test_the_committed_report_exists_and_names_every_query():
    text = (ROOT / "sql" / "report.md").read_text()
    for path in (ROOT / "sql" / "queries").glob("*.sql"):
        assert f"## {path.stem}" in text


def test_request_log_query_on_made_up_rows():
    from decimal import Decimal

    import live_requests as R  # sql/live_requests.py

    items = [{"time": "2026-12-28T23:59:00+00:00", "endpoint": "predict", "failure_probability": Decimal("0.9"),
              "flagged": True, "risk_level": "high", "user_history": "default (unknown user)", "group_history": "x",
              "tasks": Decimal(1), "instances": Decimal(1), "gpus": Decimal("0.5"), "pk": "prediction"},
             {"time": "2026-12-29T00:01:00+00:00", "endpoint": "predict", "failure_probability": Decimal("0.1"),
              "flagged": False, "risk_level": "low", "user_history": "snapshot", "group_history": "x",
              "tasks": Decimal(2), "instances": Decimal(4), "gpus": Decimal(1), "pk": "prediction"},
             {"time": "2026-12-29T05:00:00+00:00", "endpoint": "explain", "failure_probability": Decimal("0.3"),
              "flagged": True, "risk_level": "elevated", "user_history": "snapshot", "group_history": "x",
              "tasks": Decimal(1), "instances": Decimal(1), "gpus": Decimal(0), "pk": "prediction"}]
    result = R.analyse(R.to_frame(items))
    assert list(result["predictions"]) == [1, 2] and list(result["flagged"]) == [1, 1]
    assert list(result["flagged_pct"]) == [100.0, 50.0] and list(result["unknown_user"]) == [1, 0]
    assert result["mean_probability"].iloc[1] == pytest.approx(0.2)
    assert "smoke tests" in R.to_markdown(result, 3, "2026-12-29")
