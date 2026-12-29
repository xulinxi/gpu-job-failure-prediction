"""Experiment tracking with MLflow: record every candidate setting, its validation scores and
the chosen model, so that a later run can be compared with this one.

Usage (needs the raw trace and the optional "tracking" dependency group):
    uv run --group tracking python experiments/track_mlflow.py
    uv run --group tracking python experiments/track_mlflow.py --strengths 0.01 0.1 1

The script repeats the expanding-window cross-validation of train.py for several
regularisation strengths C of the logistic regression. For each one it logs, as one MLflow run:
the parameters, the AUC and average precision of every validation week, their means, the
threshold chosen on the out-of-fold predictions and the cost at that threshold.
The run with C = 0.1 is the configuration of the committed model; for it the script also logs
the metrics on the hold-out weeks and the files model/metrics.json and model/model.bin, and it
checks that the validation AUC equals the one train.py saved.

Runs are written to a local SQLite file (mlflow.db) and the logged files to mlartifacts/; neither
is committed. Nothing is sent anywhere.
This script only records; it never writes the model that the service uses. train.py does that.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402
import train as T  # noqa: E402

EXPERIMENT = "computeguard-predict"


def make_model(strength: float):
    """The pipeline of train.py with another regularisation strength C."""
    return make_pipeline(F.make_preprocessor(F.ALL_FEATURES, linear=True),
                         LogisticRegression(alpha=1.0 / strength, max_iter=T.MAX_ITER))


def cross_validate(X, y: np.ndarray, week: np.ndarray, strength: float) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Expanding window: train on the weeks before k, validate on week k (as in train.py)."""
    folds, oof_y, oof_p = [], [], []
    for k in F.CV_VALIDATION_WEEKS:
        train, valid = week < k, week == k
        p = make_model(strength).fit(X[train], y[train]).predict_proba(X[valid])[:, 1]
        folds.append({"validation_week": int(k), "auc": float(roc_auc_score(y[valid], p)),
                      "ap": float(average_precision_score(y[valid], p))})
        oof_y.append(y[valid])
        oof_p.append(p)
    return folds, np.concatenate(oof_y), np.concatenate(oof_p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"), help="folder with the raw trace tables")
    parser.add_argument("--store", default=str(ROOT / "mlflow.db"), help="local SQLite file for the MLflow runs")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.01, 0.1, 1.0],
                        help="values of C to compare (0.1 is the committed model)")
    args = parser.parse_args()

    jobs = F.build_job_table(F.load_raw(args.data_dir))
    rows = F.modelling_rows(F.add_calendar(F.add_history_features(jobs, jobs)))
    X = F.make_feature_frame(rows)
    y = rows["failed"].to_numpy().astype(int)
    week = rows["week"].to_numpy()
    saved = json.loads((ROOT / "model" / "metrics.json").read_text())

    tracking_uri = f"sqlite:///{Path(args.store).resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(Path(args.store).resolve().parent / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    for strength in args.strengths:
        committed = strength == T.C
        with mlflow.start_run(run_name=f"logreg C={strength:g}"):
            mlflow.log_params({"model": T.MODEL_NAME, "C": strength, "max_iter": T.MAX_ITER, "features": len(F.ALL_FEATURES),
                               "validation": "expanding window, weeks " + ", ".join(map(str, F.CV_VALIDATION_WEEKS)),
                               "fn_cost": T.FN_COST, "labelled_jobs": len(rows)})
            mlflow.set_tag("committed_model", str(committed).lower())
            folds, oof_y, oof_p = cross_validate(X, y, week, strength)
            for fold in folds:
                mlflow.log_metric("cv_auc", fold["auc"], step=fold["validation_week"])
                mlflow.log_metric("cv_ap", fold["ap"], step=fold["validation_week"])
            mean_auc = float(np.mean([fold["auc"] for fold in folds]))
            threshold = T.choose_threshold(oof_y, oof_p)
            mlflow.log_metrics({"cv_mean_auc": mean_auc, "cv_mean_ap": float(np.mean([fold["ap"] for fold in folds])),
                                "cv_min_auc": min(fold["auc"] for fold in folds), "threshold": threshold,
                                "cv_cost_per_1000": T.expected_cost(oof_y, oof_p, threshold)})
            line = f"C={strength:<5g} mean CV AUC {mean_auc:.4f}  threshold {threshold:.2f}"
            if committed:
                if abs(mean_auc - saved["cross_validation"]["mean_auc"]) > 1e-9:
                    raise SystemExit(f"C={strength:g} gives CV AUC {mean_auc}, but model/metrics.json says "
                                     f"{saved['cross_validation']['mean_auc']}: the data or the code has changed")
                for name, metrics in saved["test"].items():
                    mlflow.log_metrics({f"test_{name}_{key}": float(value) for key, value in metrics.items()
                                        if key in ("auc", "average_precision", "brier", "recall", "precision", "cost_per_1000")})
                mlflow.log_artifact(str(ROOT / "model" / "metrics.json"))
                mlflow.log_artifact(str(ROOT / "model" / "model.bin"))
                line += "  <- committed model (matches model/metrics.json)"
            print(line)
    print(f"runs written to {args.store}; look at them with:\n"
          f"  uv run --group tracking mlflow ui --backend-store-uri '{tracking_uri}'")


if __name__ == "__main__":
    main()
