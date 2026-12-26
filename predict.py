"""Web service: predict at submission time whether a GPU job will fail.

Run locally:
    uvicorn predict:app --host 0.0.0.0 --port 9696
    # interactive docs: http://localhost:9696/docs

The service loads one file written by train.py (model/model.bin): the fitted scikit-learn
pipeline, the decision threshold and a snapshot of the recent history of every user and job
group that was active at the end of the trace.

A request describes the job as it is submitted (who submits it, which tasks, how much CPU,
memory and GPU). The history features come from, in this order:
  1. the optional "history" object of the request (for a platform that keeps its own counters),
  2. the snapshot, if the user / group is known,
  3. neutral defaults for a user / group the service has never seen.
The request features are computed with the same code as in training (features.py).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Body, FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator

import features as F

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent / "model" / "model.bin"))
HIGH_RISK = 0.5  # probabilities from here on are reported as "high" risk

with open(MODEL_PATH, "rb") as f_in:
    ARTIFACT = pickle.load(f_in)
PIPELINE = ARTIFACT["pipeline"]
THRESHOLD: float = ARTIFACT["threshold"]
HISTORY: dict = ARTIFACT["history"]
METADATA: dict = ARTIFACT["metadata"]
USER_HISTORY_FEATURES = [name for name in F.HISTORY_NUMERIC if name.startswith("user_")]
GROUP_HISTORY_FEATURES = [name for name in F.HISTORY_NUMERIC if name.startswith("group_")]


class Task(BaseModel):
    """One task (role) of the job. Resources are per instance."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1, max_length=64, description="Task role, e.g. worker, ps, tensorflow, PyTorchWorker")
    instances: int = Field(1, ge=1, le=100_000, description="Number of instances of this task")
    cpu_cores: float = Field(ge=0, le=1_000, description="CPU cores per instance")
    memory_gb: float = Field(ge=0, le=10_000, description="Memory per instance, GB")
    gpus: float = Field(0, ge=0, le=64, description="GPUs per instance; fractions mean a shared GPU (0.5 = half)")


class JobRequest(BaseModel):
    """A job at the moment it is submitted."""

    model_config = ConfigDict(extra="forbid")

    user: str | None = Field(None, max_length=128, description="User id (hash from the trace). Unknown users are fine.")
    group: str | None = Field(None, max_length=128, description="Job group id: repeats of the same job share it.")
    tasks: list[Task] = Field(min_length=1, max_length=32)
    gpu_type_spec: str | None = Field(None, max_length=32, description="GPU model the user asked for, e.g. T4, V100")
    workload: str | None = Field(None, max_length=32, description="Workload tag, e.g. bert, ctr, nmt, resnet")
    history: dict[str, float] | None = Field(
        None, description="Optional: your own values for any of the history features; overrides the snapshot.")

    @field_validator("history")
    @classmethod
    def known_history_features(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value:
            unknown = sorted(set(value) - set(F.HISTORY_NUMERIC))
            if unknown:
                raise ValueError(f"unknown history features {unknown}; allowed: {F.HISTORY_NUMERIC}")
            if any(v < 0 for v in value.values()):
                raise ValueError("history values cannot be negative")
            shares = {k: v for k, v in value.items() if "fail_rate" in k or k.endswith("last_failed")}
            if any(v > 1 for v in shares.values()):
                raise ValueError("failure rates and last_failed flags must be between 0 and 1")
        return value


class Prediction(BaseModel):
    failure_probability: float = Field(description="Estimated probability that the job ends with status Failed")
    flagged: bool = Field(description="True if the probability is at or above the decision threshold")
    risk_level: Literal["low", "elevated", "high"]
    threshold: float = Field(description="Decision threshold (a missed failure costs 5 false alarms)")
    history_source: dict[str, str] = Field(description="Where the user / group history came from")


EXAMPLES = {
    "new_user": {
        "summary": "Unknown user and group (cold start)",
        "description": "Nothing is known about the submitter, so only the request itself is used.",
        "value": {
            "user": "a-new-user",
            "tasks": [{"role": "worker", "instances": 1, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 0.5}],
        },
    },
    "failing_group": {
        "summary": "Repeat of a job group whose recent runs failed",
        "description": "The caller passes its own history counters for the user and the job group.",
        "value": {
            "user": "team-a", "group": "nightly-training",
            "tasks": [{"role": "ps", "instances": 2, "cpu_cores": 6, "memory_gb": 19.5, "gpus": 0},
                      {"role": "worker", "instances": 8, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 1}],
            "history": {"user_sub_1h": 3, "user_sub_1d": 12, "user_sub_7d": 40, "user_known_1d": 9,
                        "user_fail_rate_1d": 0.7, "user_known_7d": 35, "user_fail_rate_7d": 0.45,
                        "user_last_failed": 1, "user_hours_since_known": 0.2, "group_sub_7d": 10,
                        "group_known_7d": 8, "group_fail_rate_7d": 0.8, "group_last_failed": 1,
                        "group_hours_since_known": 0.2},
        },
    },
    "healthy_group": {
        "summary": "Repeat of a job group that has been succeeding",
        "value": {
            "user": "team-b", "group": "hourly-eval",
            "tasks": [{"role": "PyTorchWorker", "instances": 4, "cpu_cores": 8, "memory_gb": 40, "gpus": 1}],
            "workload": "bert",
            "history": {"user_sub_1d": 30, "user_sub_7d": 200, "user_known_1d": 30, "user_fail_rate_1d": 0.03,
                        "user_known_7d": 200, "user_fail_rate_7d": 0.03, "user_last_failed": 0,
                        "user_hours_since_known": 0.5, "group_sub_7d": 150, "group_known_7d": 150,
                        "group_fail_rate_7d": 0.01, "group_last_failed": 0, "group_hours_since_known": 0.5},
        },
    },
}

app = FastAPI(
    title="ComputeGuard Predict",
    description="Predicts at submission time whether a GPU cluster job will fail. "
                "Trained on the Alibaba PAI GPU cluster trace 2020.",
    version="1.0.0",
)


def lookup_history(job: JobRequest) -> tuple[dict[str, float], dict[str, str]]:
    """History features for the request and a note on where each half came from."""
    history = F.default_history()
    source = {"user": "default (unknown user)", "group": "default (unknown group)"}
    if job.user is not None and job.user in HISTORY["user"]:
        history.update(HISTORY["user"][job.user])
        source["user"] = "snapshot"
    if job.group is not None and job.group in HISTORY["group"]:
        history.update(HISTORY["group"][job.group])
        source["group"] = "snapshot"
    if job.history:
        history.update(job.history)
        if any(name in job.history for name in USER_HISTORY_FEATURES):
            source["user"] = "request"
        if any(name in job.history for name in GROUP_HISTORY_FEATURES):
            source["group"] = "request"
    return history, source


def predict_job(job: JobRequest) -> Prediction:
    history, source = lookup_history(job)
    tasks = [  # the trace's units: plan_cpu and plan_gpu are percentages of one core / one GPU
        {"task_name": t.role, "inst_num": t.instances, "plan_cpu": t.cpu_cores * 100.0,
         "plan_mem": t.memory_gb, "plan_gpu": t.gpus * 100.0}
        for t in job.tasks
    ]
    X = F.features_for_request(tasks, job.gpu_type_spec, job.workload, history)
    probability = float(PIPELINE.predict_proba(X)[0, 1])
    risk = "high" if probability >= max(HIGH_RISK, THRESHOLD) else "elevated" if probability >= THRESHOLD else "low"
    return Prediction(failure_probability=round(probability, 6), flagged=probability >= THRESHOLD,
                      risk_level=risk, threshold=THRESHOLD, history_source=source)


@app.get("/", summary="Service information")
def root() -> dict:
    return {
        "service": "ComputeGuard Predict: GPU job failure prediction",
        "docs": "/docs",
        "predict": "POST /predict",
        "model": METADATA["model"],
        "trained_at": METADATA["trained_at"],
        "threshold": THRESHOLD,
        "known_users": len(HISTORY["user"]),
        "known_groups": len(HISTORY["group"]),
    }


@app.get("/health", summary="Health check")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", summary="Failure probability for a submitted job")
def predict(job: Annotated[JobRequest, Body(openapi_examples=EXAMPLES)]) -> Prediction:
    return predict_job(job)
