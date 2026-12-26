"""Train the final GPU job failure model and save everything the web service needs.

Usage:
    python train.py                              # downloads the trace if needed
    python train.py --data-dir data/raw --output model/model.bin

The modelling choices (features, model family, regularisation strength, cost ratio) were made in
notebook.ipynb. This script reproduces the final model from the raw data:

  1. build the dataset with features.py (one row per job, point-in-time history features);
  2. repeat the expanding-window cross-validation to get out-of-fold predictions and pick the
     decision threshold that minimises the expected cost of errors;
  3. train on weeks 0-5 and report the metrics on the hold-out weeks 6-7;
  4. take a snapshot of the recent history of every active user and job group at the end of
     the trace (the web service uses it as a small read-only feature store);
  5. save model + threshold + snapshot + metadata in one file, the metrics as JSON, and a few
     example requests with their expected predictions for the API tests.
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline

import features as F
from download_data import ensure_data

# --------------------------------------------------------------------------------------
# Final configuration (selected in notebook.ipynb, sections 5 and 7)
# --------------------------------------------------------------------------------------
MODEL_NAME = "logistic regression"
C = 0.1              # inverse regularisation strength
MAX_ITER = 2000
FN_COST = 5.0        # a missed failure is assumed to cost as much as 5 false alarms
THRESHOLD_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)
N_TEST_CASES = 30    # example requests saved for the API parity test
RANDOM_STATE = 1


def make_model() -> Pipeline:
    """Preprocessing + logistic regression. scikit-learn 1.10 calls the strength alpha = 1 / C."""
    return make_pipeline(
        F.make_preprocessor(F.ALL_FEATURES, linear=True),
        LogisticRegression(alpha=1.0 / C, max_iter=MAX_ITER),
    )


def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float, fn_cost: float = FN_COST) -> float:
    """Cost per 1,000 jobs when jobs with p >= threshold are flagged (a false alarm costs 1)."""
    flagged = p >= threshold
    false_positives = int((flagged & (y == 0)).sum())
    false_negatives = int((~flagged & (y == 1)).sum())
    return (false_positives + fn_cost * false_negatives) / len(y) * 1000.0


def choose_threshold(y: np.ndarray, p: np.ndarray, fn_cost: float = FN_COST) -> float:
    costs = [expected_cost(y, p, t, fn_cost) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmin(costs))])


def cross_validate(X: pd.DataFrame, y: np.ndarray, week: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Expanding-window CV: train on weeks < k, validate on week k. Returns scores and OOF predictions."""
    rows, oof_y, oof_p = [], [], []
    for k in F.CV_VALIDATION_WEEKS:
        train, valid = week < k, week == k
        p = make_model().fit(X[train], y[train]).predict_proba(X[valid])[:, 1]
        rows.append({"validation_week": int(k), "jobs": int(valid.sum()),
                     "auc": float(roc_auc_score(y[valid], p)), "ap": float(average_precision_score(y[valid], p))})
        oof_y.append(y[valid])
        oof_p.append(p)
    return pd.DataFrame(rows), np.concatenate(oof_y), np.concatenate(oof_p)


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    flagged = p >= threshold
    true_positives = int((flagged & (y == 1)).sum())
    return {
        "jobs": int(len(y)),
        "failure_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(p.mean()),
        "flagged_share": float(flagged.mean()),
        "precision": float(true_positives / max(int(flagged.sum()), 1)),
        "recall": float(true_positives / max(int((y == 1).sum()), 1)),
        "cost_per_1000": float(expected_cost(y, p, threshold)),
        "cost_per_1000_flag_nothing": float(y.mean() * FN_COST * 1000),
        "cost_per_1000_flag_everything": float((1 - y.mean()) * 1000),
    }


def api_payload(job: pd.Series, tasks: pd.DataFrame, with_history: bool) -> dict:
    """The request body the web service expects for one job of the trace."""
    payload = {
        "user": job["user"],
        "group": None if str(job["group"]).startswith("nogroup-") else job["group"],
        "tasks": [
            {
                "role": str(t.task_name) if pd.notna(t.task_name) else "unknown",
                "instances": max(int(t.inst_num), 1) if pd.notna(t.inst_num) else 1,
                "cpu_cores": float(t.plan_cpu) / 100.0,
                "memory_gb": float(t.plan_mem),
                "gpus": float(t.plan_gpu) / 100.0 if pd.notna(t.plan_gpu) else 0.0,
            }
            for t in tasks.itertuples()
        ],
        "gpu_type_spec": None if job["gpu_type_spec"] == "none" else job["gpu_type_spec"],
        "workload": None if job["workload"] == "none" else job["workload"],
    }
    if with_history:
        payload["history"] = {name: float(job[name]) for name in F.HISTORY_NUMERIC}
    return payload


def build_test_cases(model: Pipeline, test_jobs: pd.DataFrame, task_table: pd.DataFrame, snapshot: dict) -> dict:
    """Example requests with the prediction the service must return for them.

    * parity cases: real jobs from the hold-out weeks with their offline history features
      passed explicitly, so the service has to reproduce the offline prediction exactly;
    * snapshot cases: the same kind of request without history, for users and groups that
      are in the snapshot, so the service has to find their history by itself.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    multi_task = test_jobs.index[test_jobs["n_tasks"] >= 2]
    no_history = test_jobs.index[test_jobs["group_known_7d"] == 0]
    third = N_TEST_CASES // 3
    chosen = list(rng.choice(multi_task, third, replace=False)) + list(rng.choice(no_history, third, replace=False))
    chosen += list(rng.choice(test_jobs.index.difference(chosen), N_TEST_CASES - len(chosen), replace=False))
    picked = test_jobs.loc[chosen]
    tasks_by_job = {name: frame for name, frame in
                    task_table[task_table["job_name"].isin(picked["job_name"])].groupby("job_name")}
    expected = model.predict_proba(F.make_feature_frame(picked))[:, 1]
    parity = [{"request": api_payload(job, tasks_by_job[job["job_name"]], with_history=True),
               "expected_probability": float(p)}
              for (_, job), p in zip(picked.iterrows(), expected)]

    known = test_jobs[test_jobs["user"].isin(set(snapshot["user"])) & test_jobs["group"].isin(set(snapshot["group"]))]
    known = known.loc[rng.choice(known.index, 10, replace=False)]
    tasks_by_job = {name: frame for name, frame in
                    task_table[task_table["job_name"].isin(known["job_name"])].groupby("job_name")}
    snapshot_cases = []
    for _, job in known.iterrows():
        history = {**snapshot["user"][job["user"]], **snapshot["group"][job["group"]]}
        offline = job.copy()
        for name, value in history.items():
            offline[name] = value
        p = model.predict_proba(F.make_feature_frame(offline.to_frame().T))[:, 1][0]
        snapshot_cases.append({"request": api_payload(job, tasks_by_job[job["job_name"]], with_history=False),
                               "expected_probability": float(p)})
    return {"parity": parity, "snapshot": snapshot_cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/raw", help="folder with the raw trace tables")
    parser.add_argument("--output", default="model/model.bin", help="where to save the model file")
    parser.add_argument("--test-cases", default="tests/fixtures/api_cases.json",
                        help="where to save example requests for the API tests")
    args = parser.parse_args()
    started = time.time()

    print("1/5 loading the trace and building features ...")
    data_dir = ensure_data(args.data_dir)
    raw = F.load_raw(data_dir)
    jobs = F.build_job_table(raw)
    data = F.add_calendar(F.add_history_features(jobs, jobs))
    rows = F.modelling_rows(data)
    X = F.make_feature_frame(rows)
    y = rows["failed"].to_numpy().astype(int)
    week = rows["week"].to_numpy()
    print(f"    {len(rows):,} labelled jobs, {X.shape[1]} features, failure rate {y.mean():.1%}")

    print("2/5 expanding-window cross-validation (weeks 2-5) and decision threshold ...")
    cv, oof_y, oof_p = cross_validate(X, y, week)
    threshold = choose_threshold(oof_y, oof_p)
    for row in cv.itertuples():
        print(f"    validation week {row.validation_week}: AUC {row.auc:.4f}  AP {row.ap:.4f}")
    print(f"    mean AUC {cv['auc'].mean():.4f} | threshold {threshold:.2f} (missed failure = {FN_COST:g} false alarms)")

    print("3/5 training on weeks 0-5, evaluating on the hold-out weeks 6-7 ...")
    train = week <= max(F.CV_VALIDATION_WEEKS)
    test = np.isin(week, F.TEST_WEEKS)
    model = make_model().fit(X[train], y[train])
    p_test, y_test, week_test = model.predict_proba(X[test])[:, 1], y[test], week[test]
    largest_user = rows["user"].value_counts().index[0]
    slices = {
        "all_test_jobs": np.ones(test.sum(), dtype=bool),
        "week_6_burst": week_test == 6,
        "week_7_normal": week_test == 7,
        "without_largest_user": (rows["user"].to_numpy()[test] != largest_user),
        "no_group_history": (rows["group_known_7d"].to_numpy()[test] == 0),
    }
    test_metrics = {name: evaluate(y_test[mask], p_test[mask], threshold) for name, mask in slices.items()}
    for name, m in test_metrics.items():
        print(f"    {name:22s} AUC {m['auc']:.4f}  AP {m['average_precision']:.4f}  "
              f"precision {m['precision']:.3f}  recall {m['recall']:.3f}  flagged {m['flagged_share']:.1%}")

    print("4/5 history snapshot for the web service ...")
    as_of = float(jobs["start_time"].max()) + 1.0
    snapshot = F.build_history_snapshot(jobs, as_of)
    print(f"    {len(snapshot['user']):,} users and {len(snapshot['group']):,} job groups active in the last 7 days")

    print("5/5 saving ...")
    metadata = {
        "model": MODEL_NAME,
        "params": {"C": C, "max_iter": MAX_ITER},
        "features": F.ALL_FEATURES,
        "threshold": threshold,
        "fn_cost": FN_COST,
        "fail_lag_hours": F.FAIL_LAG_S / F.HOUR,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_weeks": [0, int(max(F.CV_VALIDATION_WEEKS))],
        "test_weeks": [int(w) for w in F.TEST_WEEKS],
        "train_jobs": int(train.sum()),
        "cross_validation": {"mean_auc": float(cv["auc"].mean()), "mean_ap": float(cv["ap"].mean()),
                             "folds": cv.to_dict(orient="records")},
        "test": test_metrics,
        "snapshot": {"as_of_trace_seconds": as_of, "users": len(snapshot["user"]), "groups": len(snapshot["group"])},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as f_out:
        pickle.dump({"pipeline": model, "threshold": threshold, "history": snapshot, "metadata": metadata}, f_out,
                    protocol=pickle.HIGHEST_PROTOCOL)
    with open(output.with_name("metrics.json"), "w") as f_out:
        json.dump(metadata, f_out, indent=2)
        f_out.write("\n")

    cases_path = Path(args.test_cases)
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cases_path, "w") as f_out:
        json.dump(build_test_cases(model, rows[test], raw["pai_task_table"], snapshot), f_out, indent=1)
        f_out.write("\n")

    print(f"    model   -> {output} ({output.stat().st_size / 1e6:.1f} MB)")
    print(f"    metrics -> {output.with_name('metrics.json')}")
    print(f"    API test cases -> {cases_path}")
    print(f"done in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
