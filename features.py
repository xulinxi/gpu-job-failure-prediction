"""Feature engineering for GPU job failure prediction.

This module is the single source of truth for features. The notebook, ``train.py``
and the prediction service (``predict.py``) all import it, so the features computed
offline for training and online for serving cannot drift apart.

Prediction point: the moment a job is SUBMITTED. Every feature must be known at
that moment. In particular we never use

* ``end_time`` / job duration (90% of failed jobs have no end time, so it leaks the label),
* task or instance status,
* the GPU type or machine the scheduler assigned after submission,
* runtime sensor metrics (CPU / GPU / memory usage).

Two families of features are produced:

1. Request features - what the user asked for (task roles, instances, CPU, memory, GPU).
2. History features - how earlier jobs of the same user / the same repeated-job group
   ended, counted only if their outcome was already known when the new job was submitted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------------------
# Raw data schema (the trace ships CSV files without a header row)
# --------------------------------------------------------------------------------------

RAW_COLUMNS = {
    "pai_job_table": ["job_name", "inst_id", "user", "status", "start_time", "end_time"],
    "pai_task_table": [
        "job_name", "task_name", "inst_num", "status", "start_time", "end_time",
        "plan_cpu", "plan_mem", "plan_gpu", "gpu_type",
    ],
    "pai_group_tag_table": ["inst_id", "user", "gpu_type_spec", "group", "workload"],
}

STATUS_OK = "Terminated"   # the only successful final status according to the trace docs
STATUS_FAILED = "Failed"

HOUR = 3600.0
DAY = 24 * HOUR

# --------------------------------------------------------------------------------------
# Assumptions for the history features
# --------------------------------------------------------------------------------------

# When do we learn the outcome of an earlier job?
#   * successful job  -> at its recorded end_time
#   * failed job      -> at its recorded end_time when there is one (10% of failed jobs),
#                        otherwise FAIL_LAG_S seconds after submission.
# 3 hours is a round value above the 90th percentile of the time-to-failure of the failed
# jobs that do have an end time (median 220 s, p90 8,131 s = 2.3 hours). The notebook checks
# how sensitive the model is to this choice.
FAIL_LAG_S = 3 * HOUR

# Smoothed failure rate = (failures + PRIOR_STRENGTH * PRIOR_FAIL_RATE) / (n + PRIOR_STRENGTH).
# With no history the rate falls back to the prior instead of 0/0.
PRIOR_FAIL_RATE = 0.20
PRIOR_STRENGTH = 5.0

LONG_WINDOW_S = 7 * DAY    # "recent history" window
SHORT_WINDOW_S = 1 * DAY   # "today" window (user only)
BURST_WINDOW_S = 1 * HOUR  # submission burst window (user only)

TIMEZONE = "Asia/Shanghai"  # the trace keeps real time-of-day and weekday in UTC+8

# --------------------------------------------------------------------------------------
# Feature lists (column order used by every model)
# --------------------------------------------------------------------------------------

REQUEST_NUMERIC = [
    "n_tasks",        # number of task roles in the job (e.g. ps + worker = 2)
    "n_inst",         # total number of instances (containers)
    "cpu_req",        # total CPU cores requested
    "mem_req",        # total memory requested, GB
    "gpu_req",        # total GPUs requested (can be fractional: GPU sharing)
    "max_plan_cpu",   # largest per-instance CPU request, cores
    "max_plan_mem",   # largest per-instance memory request, GB
    "max_plan_gpu",   # largest per-instance GPU request, GPUs
    "uses_gpu",       # 1 if any task requests a GPU
    "frac_gpu",       # 1 if any task requests a fraction of a GPU
]
# Hour of day and weekday of the submission are computed for the EDA (add_time_features) but
# are deliberately NOT model inputs: their apparent effect is the signature of one heavy user
# and they add nothing in time-based cross-validation (see the notebook, sections 3.4 and 6.3).
REQUEST_CATEGORICAL = [
    "roles",          # task-role signature, e.g. "ps+worker", "tensorflow", "PyTorchWorker"
    "gpu_type_spec",  # GPU model the USER asked for ("none" when not specified)
    "workload",       # workload tag from the trace authors ("none" when unknown)
]
HISTORY_NUMERIC = [
    "user_sub_1h", "user_sub_1d", "user_sub_7d",
    "user_known_1d", "user_fail_rate_1d",
    "user_known_7d", "user_fail_rate_7d",
    "user_last_failed", "user_hours_since_known",
    "group_sub_7d", "group_known_7d", "group_fail_rate_7d",
    "group_last_failed", "group_hours_since_known",
]

NUMERIC_FEATURES = REQUEST_NUMERIC + HISTORY_NUMERIC
CATEGORICAL_FEATURES = REQUEST_CATEGORICAL
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that must never be used as model inputs (documented here for reviewers).
#   request_incomplete: a task of the job has no CPU / memory request in the trace. This only
#   happens for tasks that never completed, and every labelled job with such a task failed, so
#   the flag is a symptom of the outcome. These jobs are not used as modelling rows at all.
LEAKY_COLUMNS = ["end_time", "known_at", "status", "gpu_type", "inst_id", "job_name", "request_incomplete"]

# --------------------------------------------------------------------------------------
# Time-based split (the trace covers 69 days)
# --------------------------------------------------------------------------------------

# Days 0-5 hold only a few hundred jobs and days 6-12 are needed to fill the 7-day history
# window, so modelling starts on day 13. From there the data is cut into 8 weeks (0-7).
FIRST_MODEL_DAY = 13
CV_VALIDATION_WEEKS = (2, 3, 4, 5)   # expanding window: train on weeks < k, validate on week k
TEST_WEEKS = (6, 7)                  # final hold-out, never used for model selection


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def load_raw(data_dir: str | Path = "data/raw") -> dict[str, pd.DataFrame]:
    """Read the three raw trace tables used by this project."""
    data_dir = Path(data_dir)
    tables = {}
    for name, columns in RAW_COLUMNS.items():
        path = data_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python download_data.py` first to fetch the trace."
            )
        tables[name] = pd.read_csv(path, header=None, names=columns)
    return tables


# --------------------------------------------------------------------------------------
# Request features
# --------------------------------------------------------------------------------------

def summarize_tasks(task: pd.DataFrame) -> pd.DataFrame:
    """Collapse task rows into one row of request features per job.

    ``task`` needs the columns job_name, task_name, inst_num, plan_cpu, plan_mem, plan_gpu.
    plan_cpu and plan_gpu are percentages in the trace (600 = 6 cores, 50 = half a GPU).
    The same function is used for the whole trace and for a single API request.
    """
    t = task[["job_name", "task_name", "inst_num", "plan_cpu", "plan_mem", "plan_gpu"]].copy()
    t["task_name"] = t["task_name"].astype("object").where(t["task_name"].notna(), "unknown")
    t["inst_num"] = pd.to_numeric(t["inst_num"]).fillna(1.0).clip(lower=1.0)
    for col in ["plan_cpu", "plan_mem", "plan_gpu"]:
        t[col] = pd.to_numeric(t[col])
    # Not a feature: marks jobs whose request is only partly recorded (see LEAKY_COLUMNS).
    t["request_incomplete"] = (t["plan_cpu"].isna() | t["plan_mem"].isna()).astype(float)
    # A missing GPU request means "no GPU" (typical for parameter servers).
    t["cpu_cores"] = t["plan_cpu"].fillna(0.0) / 100.0
    t["mem_gb"] = t["plan_mem"].fillna(0.0)
    t["gpus"] = t["plan_gpu"].fillna(0.0) / 100.0
    t["cpu_total"] = t["cpu_cores"] * t["inst_num"]
    t["mem_total"] = t["mem_gb"] * t["inst_num"]
    t["gpu_total"] = t["gpus"] * t["inst_num"]
    t["frac_gpu"] = ((t["gpus"] > 0) & (t["gpus"] < 1)).astype(float)

    grouped = t.groupby("job_name", sort=False)
    out = grouped.agg(
        n_tasks=("task_name", "size"),
        n_inst=("inst_num", "sum"),
        cpu_req=("cpu_total", "sum"),
        mem_req=("mem_total", "sum"),
        gpu_req=("gpu_total", "sum"),
        max_plan_cpu=("cpu_cores", "max"),
        max_plan_mem=("mem_gb", "max"),
        max_plan_gpu=("gpus", "max"),
        frac_gpu=("frac_gpu", "max"),
        request_incomplete=("request_incomplete", "max"),
    )
    out["n_tasks"] = out["n_tasks"].astype(float)
    out["uses_gpu"] = (out["gpu_req"] > 0).astype(float)

    # Role signature: sorted unique task names joined with "+".
    pairs = t[["job_name", "task_name"]].drop_duplicates().sort_values(["job_name", "task_name"])
    roles = pairs.groupby("job_name", sort=False)["task_name"].agg("+".join)
    out["roles"] = roles.reindex(out.index).astype("object")
    return out.reset_index()


def add_time_features(df: pd.DataFrame, time_col: str = "start_time") -> pd.DataFrame:
    """Hour of day and weekday of the submission, in the trace's local time (UTC+8)."""
    local = pd.to_datetime(df[time_col], unit="s", utc=True).dt.tz_convert(TIMEZONE)
    df = df.copy()
    df["hour"] = local.dt.hour + local.dt.minute / 60.0
    df["weekday"] = local.dt.day_of_week.astype(float)
    return df


def build_job_table(raw: dict[str, pd.DataFrame], fail_lag_s: float = FAIL_LAG_S) -> pd.DataFrame:
    """Clean the raw tables and return one row per submitted job.

    Columns: identifiers, request features, the label ``failed`` (1 failed, 0 succeeded,
    NaN when the final outcome is unknown) and ``known_at`` (when the outcome became
    observable, used only to build history features for LATER jobs).
    """
    job = raw["pai_job_table"].copy()
    # Jobs still waiting in the queue never started: no submission timestamp, no outcome.
    job = job[job["start_time"].notna()].drop_duplicates("job_name")

    req = summarize_tasks(raw["pai_task_table"])
    tag = raw["pai_group_tag_table"].drop_duplicates("inst_id")[
        ["inst_id", "gpu_type_spec", "group", "workload"]
    ]

    df = job.merge(req, on="job_name", how="left").merge(tag, on="inst_id", how="left")

    # Label: only "Terminated" is a success. "Running" has no recorded outcome.
    failed = pd.Series(np.nan, index=df.index, dtype=float)
    failed[df["status"] == STATUS_OK] = 0.0
    failed[df["status"] == STATUS_FAILED] = 1.0
    df["failed"] = failed

    df["known_at"] = outcome_known_at(df["start_time"], df["end_time"], df["failed"], fail_lag_s)

    for col in ["gpu_type_spec", "workload"]:
        df[col] = df[col].astype("object").where(df[col].notna(), "none")
    df["roles"] = df["roles"].astype("object").where(df["roles"].notna(), "unknown")
    # Jobs without a group tag get a unique placeholder so they share no history.
    df["group"] = df["group"].astype("object").where(df["group"].notna(), "nogroup-" + df["job_name"])
    df["user"] = df["user"].astype("object")

    df = add_time_features(df)
    return df.sort_values("start_time", kind="stable").reset_index(drop=True)


def outcome_known_at(start_time, end_time, failed, fail_lag_s: float = FAIL_LAG_S) -> pd.Series:
    """Time at which the outcome of each job became observable (NaN = never).

    An outcome is never treated as known before the job was submitted: a record whose end
    time lies before its start time would otherwise let a job see its own label. The trace
    has no such record, the guard keeps it that way for other data.
    """
    start_time, end_time, failed = (pd.Series(x).astype(float) for x in (start_time, end_time, failed))
    known = end_time.copy()
    no_end_failed = (failed == 1.0) & end_time.isna()
    known[no_end_failed] = start_time[no_end_failed] + fail_lag_s
    ends_before_start = known < start_time
    known[ends_before_start] = start_time[ends_before_start]
    known[failed.isna()] = np.nan
    return known


# --------------------------------------------------------------------------------------
# History features (point-in-time correct)
# --------------------------------------------------------------------------------------

def _counts_before(queries: pd.DataFrame, events: pd.DataFrame, value_cols: list[str],
                   offset: float, inclusive: bool) -> pd.DataFrame:
    """Cumulative event totals per key at ``t - offset`` for every query row.

    ``events`` holds per-key running totals in ``value_cols`` and is sorted by ``time``.
    ``queries`` has ``key`` and ``t`` and is sorted by ``t``. Returns a frame aligned with
    ``queries`` (same order) with the totals, 0 where the key has no earlier event.
    """
    left = queries[["key", "t"]].copy()
    left["t_q"] = left["t"] - offset
    merged = pd.merge_asof(
        left, events[["key", "time"] + value_cols],
        left_on="t_q", right_on="time", by="key",
        direction="backward", allow_exact_matches=inclusive,
    )
    return merged[value_cols + ["time"]].fillna({c: 0.0 for c in value_cols})


def _history_for_key(queries: pd.DataFrame, events: pd.DataFrame, prefix: str,
                     windows: dict[str, float], burst_window: float | None) -> pd.DataFrame:
    """History features of one entity type (user or group) for every query row.

    queries: columns key, t  (sorted by t)
    events : columns key, start_time, known_at, failed  (all earlier jobs)
    """
    out = pd.DataFrame(index=queries.index)

    # --- stream 1: submissions (no label needed, known immediately) -------------------
    sub = events[["key", "start_time"]].rename(columns={"start_time": "time"}).sort_values("time", kind="stable")
    sub["n_sub"] = sub.groupby("key", sort=False).cumcount() + 1.0
    now_sub = _counts_before(queries, sub, ["n_sub"], 0.0, inclusive=False)["n_sub"].to_numpy()
    sub_windows = dict(windows)
    if burst_window is not None:
        sub_windows = {"1h": burst_window, **sub_windows}
    for name, width in sub_windows.items():
        past = _counts_before(queries, sub, ["n_sub"], width, inclusive=True)["n_sub"].to_numpy()
        out[f"{prefix}_sub_{name}"] = now_sub - past

    # --- stream 2: outcomes, placed at the time they became known ---------------------
    known = events.loc[events["known_at"].notna(), ["key", "known_at", "failed"]]
    known = known.rename(columns={"known_at": "time"}).sort_values("time", kind="stable")
    grouped = known.groupby("key", sort=False)
    known["n_known"] = grouped.cumcount() + 1.0
    known["n_failed"] = grouped["failed"].cumsum()
    known["last_failed"] = known["failed"]

    now = _counts_before(queries, known, ["n_known", "n_failed", "last_failed"], 0.0, inclusive=False)
    longest = max(windows.values())
    for name, width in windows.items():
        past = _counts_before(queries, known, ["n_known", "n_failed"], width, inclusive=True)
        n = now["n_known"].to_numpy() - past["n_known"].to_numpy()
        f = now["n_failed"].to_numpy() - past["n_failed"].to_numpy()
        out[f"{prefix}_known_{name}"] = n
        out[f"{prefix}_fail_rate_{name}"] = (f + PRIOR_STRENGTH * PRIOR_FAIL_RATE) / (n + PRIOR_STRENGTH)

    # Most recent known outcome inside the longest window (prior when there is none).
    age = queries["t"].to_numpy() - now["time"].to_numpy()
    recent = ~np.isnan(age) & (age < longest)
    out[f"{prefix}_last_failed"] = np.where(recent, now["last_failed"].to_numpy(), PRIOR_FAIL_RATE)
    out[f"{prefix}_hours_since_known"] = np.where(recent, age, longest) / HOUR
    return out


def add_history_features(queries: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add user and group history features to ``queries``.

    queries: rows to compute features for; needs user, group, start_time.
    events : the pool of earlier jobs; needs user, group, start_time, known_at, failed.
             Passing the full job table is safe: a job only sees events strictly before
             its own submission time, and outcomes only once ``known_at`` has passed.
    """
    q = queries.reset_index(drop=True)
    order = np.argsort(q["start_time"].to_numpy(), kind="stable")
    q_sorted = q.iloc[order]
    parts = []
    for entity, windows, burst in [
        ("user", {"1d": SHORT_WINDOW_S, "7d": LONG_WINDOW_S}, BURST_WINDOW_S),
        ("group", {"7d": LONG_WINDOW_S}, None),
    ]:
        qk = pd.DataFrame({"key": q_sorted[entity].astype("object").to_numpy(),
                           "t": q_sorted["start_time"].astype(float).to_numpy()})
        ev = pd.DataFrame({"key": events[entity].astype("object").to_numpy(),
                           "start_time": events["start_time"].astype(float).to_numpy(),
                           "known_at": events["known_at"].astype(float).to_numpy(),
                           "failed": events["failed"].astype(float).to_numpy()})
        parts.append(_history_for_key(qk, ev, entity, windows, burst))
    hist = pd.concat(parts, axis=1)[HISTORY_NUMERIC]
    # undo the sort so the result lines up with the input rows
    restored = np.empty_like(order)
    restored[order] = np.arange(len(order))
    hist = hist.iloc[restored].reset_index(drop=True)
    result = q.copy()
    for col in HISTORY_NUMERIC:
        result[col] = hist[col].to_numpy()
    result.index = queries.index
    return result


def default_history() -> dict[str, float]:
    """History features of a user / group that has never been seen."""
    values = {}
    for name in HISTORY_NUMERIC:
        if "fail_rate" in name or name.endswith("last_failed"):
            values[name] = PRIOR_FAIL_RATE
        elif name.endswith("hours_since_known"):
            values[name] = LONG_WINDOW_S / HOUR
        else:
            values[name] = 0.0
    return values


def build_history_snapshot(events: pd.DataFrame, as_of: float) -> dict[str, dict[str, dict[str, float]]]:
    """History features of every recently active user and group at time ``as_of``.

    The prediction service ships this snapshot next to the model and uses it as a small
    read-only feature store: a request names a user (and optionally a group) and the
    service looks up their recent history. Entities with no activity in the last
    LONG_WINDOW_S are left out; the service falls back to ``default_history()``.
    """
    in_window = (events["start_time"] > as_of - LONG_WINDOW_S) | (events["known_at"] > as_of - LONG_WINDOW_S)
    recent = events[in_window & (events["start_time"] < as_of)]
    snapshot: dict[str, dict[str, dict[str, float]]] = {"user": {}, "group": {}}
    users = recent["user"].dropna().unique()
    groups = recent.loc[~recent["group"].astype(str).str.startswith("nogroup-"), "group"].dropna().unique()

    q_user = pd.DataFrame({"user": users, "group": "__no_such_group__", "start_time": as_of})
    q_group = pd.DataFrame({"user": "__no_such_user__", "group": groups, "start_time": as_of})
    user_cols = [c for c in HISTORY_NUMERIC if c.startswith("user_")]
    group_cols = [c for c in HISTORY_NUMERIC if c.startswith("group_")]
    if len(q_user):
        feats = add_history_features(q_user, events)
        snapshot["user"] = {u: {c: float(v) for c, v in zip(user_cols, row)}
                            for u, row in zip(feats["user"], feats[user_cols].to_numpy())}
    if len(q_group):
        feats = add_history_features(q_group, events)
        snapshot["group"] = {g: {c: float(v) for c, v in zip(group_cols, row)}
                             for g, row in zip(feats["group"], feats[group_cols].to_numpy())}
    return snapshot


# --------------------------------------------------------------------------------------
# Assembling model inputs
# --------------------------------------------------------------------------------------

def make_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select and type the model input columns (same order for training and serving)."""
    X = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(df[col]).astype(float)
    for col in CATEGORICAL_FEATURES:
        X[col] = df[col].astype("object").where(df[col].notna(), "none").astype(str)
    return X[ALL_FEATURES]


# Heavy-tailed counts and sizes: a linear model sees them on a log scale.
LOG_FEATURES = [
    "n_tasks", "n_inst", "cpu_req", "mem_req", "gpu_req", "max_plan_cpu", "max_plan_mem", "max_plan_gpu",
    "user_sub_1h", "user_sub_1d", "user_sub_7d", "user_known_1d", "user_known_7d", "user_hours_since_known",
    "group_sub_7d", "group_known_7d", "group_hours_since_known",
]
RARE_CATEGORY_MIN_COUNT = 100  # categories seen fewer times in training are pooled into one


def make_preprocessor(columns: list[str] | None = None, linear: bool = False) -> ColumnTransformer:
    """Turn a feature frame into the numeric matrix a model needs.

    Columns listed in NUMERIC_FEATURES are numeric, all others are categorical and one-hot
    encoded (rare categories pooled, unknown categories at prediction time handled).
    Tree models take the numbers as they are. With ``linear=True`` the numbers are put on
    comparable scales: log1p for LOG_FEATURES, then standardisation.
    """
    columns = ALL_FEATURES if columns is None else list(columns)
    numeric = [c for c in columns if c in NUMERIC_FEATURES]
    categorical = [c for c in columns if c not in NUMERIC_FEATURES]
    if linear:
        logs = [c for c in numeric if c in LOG_FEATURES]
        plain = [c for c in numeric if c not in LOG_FEATURES]
        steps = [
            ("log", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                  StandardScaler()), logs),
            ("plain", StandardScaler(), plain),
        ]
    else:
        steps = [("num", "passthrough", numeric)]
    if categorical:
        steps.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                           min_frequency=RARE_CATEGORY_MIN_COUNT, sparse_output=False),
                      categorical))
    return ColumnTransformer([step for step in steps if step[2]], verbose_feature_names_out=False)


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``day`` (days since the first submission in the trace) and ``week``.

    ``week`` counts from FIRST_MODEL_DAY; earlier jobs get week -1 and are used only as
    history for later jobs, never as training or evaluation rows.
    """
    df = df.copy()
    day = ((df["start_time"] - df["start_time"].min()) // DAY).astype(int)
    df["day"] = day
    df["week"] = np.where(day >= FIRST_MODEL_DAY, (day - FIRST_MODEL_DAY) // 7, -1)
    return df


def build_dataset(data_dir: str | Path = "data/raw", fail_lag_s: float = FAIL_LAG_S) -> pd.DataFrame:
    """Raw trace -> one row per job with label, calendar columns and all features."""
    jobs = build_job_table(load_raw(data_dir), fail_lag_s=fail_lag_s)
    return add_calendar(add_history_features(jobs, jobs))


def modelling_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Jobs with a known outcome and a fully recorded request inside the modelling period."""
    return data[data["failed"].notna() & (data["week"] >= 0) & (data["request_incomplete"] == 0)]


def features_for_request(tasks: list[dict], gpu_type_spec: str | None, workload: str | None,
                         history: dict[str, float]) -> pd.DataFrame:
    """Build the one-row model input for a job submitted through the API.

    ``tasks`` uses the trace's units: task_name, inst_num, plan_cpu (100 = 1 core),
    plan_mem (GB), plan_gpu (100 = 1 GPU). ``history`` holds any of the HISTORY_NUMERIC
    values; missing ones fall back to ``default_history()``.

    The history is brought to the encoding used in training: when the newest known outcome
    is 7 days old or older, ``*_hours_since_known`` is 168 and ``*_last_failed`` is the prior.
    """
    task_df = pd.DataFrame(tasks)
    for col in ["task_name", "inst_num", "plan_cpu", "plan_mem", "plan_gpu"]:
        if col not in task_df.columns:
            task_df[col] = np.nan
    task_df["job_name"] = "request"
    row = summarize_tasks(task_df)
    row["gpu_type_spec"] = gpu_type_spec or "none"
    row["workload"] = workload or "none"
    merged = {**default_history(), **{k: v for k, v in history.items() if k in HISTORY_NUMERIC}}
    longest_h = LONG_WINDOW_S / HOUR
    for entity in ("user", "group"):
        if merged[f"{entity}_hours_since_known"] >= longest_h:  # nothing known in the last 7 days
            merged[f"{entity}_hours_since_known"] = longest_h
            merged[f"{entity}_last_failed"] = PRIOR_FAIL_RATE
    for col in HISTORY_NUMERIC:
        row[col] = float(merged[col])
    return make_feature_frame(row)
