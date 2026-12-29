"""Web service: predict at submission time whether a GPU job will fail.

Run locally:
    uvicorn predict:app --host 0.0.0.0 --port 9696
    # interactive docs: http://localhost:9696/docs

The service loads one file written by train.py (model/model.bin): the fitted scikit-learn
pipeline, the decision threshold and a snapshot of the recent history of every user and job
group that was active at the end of the trace.

A request describes the job as it is submitted (who submits it, which tasks, how much CPU,
memory and GPU). The request features are computed with the same code as in training
(features.py). The history features are NOT computed here: they come from, in this order:
  1. the optional "history" object of the request (for a platform that keeps its own counters),
  2. the snapshot, if the user / group is known,
  3. neutral defaults for a user / group the service has never seen.
The answer says which source was used (history_source) and which categorical inputs the model
has never seen (unknown_inputs).
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

import explain as E
import features as F
import request_log

if TYPE_CHECKING:
    import pandas as pd

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent / "model" / "model.bin"))
UI_PAGE = (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
HIGH_RISK = 0.5  # probabilities from here on are reported as "high" risk

with open(MODEL_PATH, "rb") as f_in:
    ARTIFACT = pickle.load(f_in)
PIPELINE = ARTIFACT["pipeline"]
THRESHOLD: float = ARTIFACT["threshold"]
HISTORY: dict = ARTIFACT["history"]
METADATA: dict = ARTIFACT["metadata"]
HISTORY_FEATURES = {entity: [name for name in F.HISTORY_NUMERIC if name.startswith(f"{entity}_")]
                    for entity in ("user", "group")}
# Counters over nested time windows: the shorter window can never hold more than the longer one.
NESTED_COUNTERS = [("user_sub_1h", "user_sub_1d"), ("user_sub_1d", "user_sub_7d"), ("user_known_1d", "user_known_7d")]
MAX_COUNT = 10_000_000  # sanity cap only: counts far above the trace's (tens of thousands a week) are still extrapolated
MAX_ERRORS_SHOWN = 20   # a 422 answer lists at most this many problems ...
MAX_NAME_SHOWN = 64     # ... and at most this many characters of a field name that the caller made up


def _fitted_categories() -> dict[str, list[str]]:
    """The values of each categorical feature that the saved encoder was fitted on."""
    for name, encoder, columns in PIPELINE.steps[0][1].transformers_:
        if name == "cat":
            return {column: [str(c) for c in categories]
                    for column, categories in zip(columns, encoder.categories_)}
    raise RuntimeError("the saved pipeline has no categorical encoder")


FITTED_CATEGORIES = _fitted_categories()
# Lower-cased spelling -> spelling the model was trained on ("t4" -> "T4", "pytorchworker" -> "PyTorchWorker").
KNOWN_SPELLING = {
    "role": {part.casefold(): part for signature in FITTED_CATEGORIES["roles"] for part in signature.split("+")},
    "gpu_type_spec": {c.casefold(): c for c in FITTED_CATEGORIES["gpu_type_spec"]},
    "workload": {c.casefold(): c for c in FITTED_CATEGORIES["workload"]},
}
KNOWN_GPU_MODELS = sorted(c for c in FITTED_CATEGORIES["gpu_type_spec"] if c != "none")
KNOWN_WORKLOADS = sorted(c for c in FITTED_CATEGORIES["workload"] if c != "none")


class Task(BaseModel):
    """One task (role) of the job. Resources are per instance."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1, max_length=64,
                      description="Task role, e.g. worker, ps, tensorflow, PyTorchWorker (upper or lower case). "
                                  "One task per role.")
    instances: int = Field(1, ge=1, le=100_000, description="Number of instances of this task")
    cpu_cores: float = Field(ge=0, le=1_000, allow_inf_nan=False, description="CPU cores per instance")
    memory_gb: float = Field(ge=0, le=10_000, allow_inf_nan=False, description="Memory per instance, GB")
    gpus: float = Field(0, ge=0, le=64, allow_inf_nan=False,
                        description="GPUs per instance; fractions mean a shared GPU (0.5 = half)")

    @field_validator("role")
    @classmethod
    def one_role_per_task(cls, value: str) -> str:
        if "+" in value:
            raise ValueError("a role name cannot contain '+'; send one task per role (ps and worker, not ps+worker)")
        return value


class JobRequest(BaseModel):
    """A job at the moment it is submitted."""

    model_config = ConfigDict(extra="forbid")

    user: str | None = Field(None, max_length=128, description="User id (hash from the trace). Unknown users are fine.")
    group: str | None = Field(None, max_length=128, description="Job group id: repeats of the same job share it.")
    tasks: list[Task] = Field(min_length=1, max_length=32)
    gpu_type_spec: str | None = Field(
        None, max_length=32,
        description=f"GPU model the user asked for, if any: {', '.join(KNOWN_GPU_MODELS)} (upper or lower case)")
    workload: str | None = Field(
        None, max_length=32,
        description=f"Workload tag, if known: {', '.join(KNOWN_WORKLOADS)} (upper or lower case)")
    history: dict[str, Annotated[float, Field(ge=0, le=MAX_COUNT, allow_inf_nan=False)]] | None = Field(
        None,
        description="Optional: your own values for the history features (the failing_group example lists all 14 "
                    "names). Send all nine user_* and / or all five group_* features; a feature that is left out "
                    "comes from the snapshot or the defaults. Rates and *_last_failed lie between 0 and 1. "
                    "*_hours_since_known of 168 or more means that no outcome became known in the last 7 days: "
                    "*_last_failed is then ignored (for a user or group that is not in the snapshot the hours "
                    "default to 168, so send both). Counters that contradict each other after the merge "
                    "(user_sub_1h above user_sub_1d, user_sub_1d above user_sub_7d, user_known_1d above "
                    "user_known_7d) are rejected with 422.")

    @field_validator("history")
    @classmethod
    def known_history_features(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value:
            unknown = sorted(set(value) - set(F.HISTORY_NUMERIC))
            if unknown:
                shown = [name[:MAX_NAME_SHOWN] for name in unknown[:5]]
                more = f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""
                raise ValueError(f"unknown history features {shown}{more}; allowed: {F.HISTORY_NUMERIC}")
            shares = {k: v for k, v in value.items() if "fail_rate" in k or k.endswith("last_failed")}
            if any(v > 1 for v in shares.values()):
                raise ValueError("failure rates and last_failed flags must be between 0 and 1")
        return value


class Prediction(BaseModel):
    failure_probability: float = Field(description="Estimated probability that the job ends with status Failed")
    flagged: bool = Field(description="True if the probability is at or above the decision threshold")
    risk_level: Literal["low", "elevated", "high"] = Field(
        description="low: below the decision threshold; elevated: at or above it; high: at or above 0.5 as well")
    threshold: float = Field(
        description="Decision threshold stored with the model (derived in training: a missed failure costs 5 false alarms)")
    history_source: dict[str, str] = Field(
        description="Where the user / group history came from: 'request', 'snapshot', 'default (unknown user)' / "
                    "'default (unknown group)', or 'request + snapshot' / 'request + default' when only some "
                    "features were sent")
    unknown_inputs: list[str] = Field(
        description="Categorical inputs (roles, gpu_type_spec, workload) with a value the model never saw in "
                    "training; they are scored the way the training pipeline scores unseen values")


class Contribution(BaseModel):
    feature: str = Field(description="Name of the model feature")
    label: str = Field(description="What the feature means")
    value: float | str = Field(description="The value this job has for the feature")
    contribution: float = Field(
        description="How far the feature moves the log-odds of failure: above 0 raises the risk, below 0 lowers it")


class Explanation(BaseModel):
    prediction: Prediction = Field(description="The same answer POST /predict gives for this job")
    base_log_odds: float = Field(
        description="The model's intercept: log-odds for a job with average numeric features, before any category is added")
    log_odds: float = Field(description="base_log_odds plus all contributions; the probability is 1 / (1 + exp(-log_odds))")
    contributions: list[Contribution] = Field(
        description="One entry per model feature (27), largest effect first. Exact for this linear model; "
                    "it describes what the model leans on, not what causes failures")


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
            "history": {"user_sub_1h": 0, "user_sub_1d": 30, "user_sub_7d": 200, "user_known_1d": 30,
                        "user_fail_rate_1d": 0.03, "user_known_7d": 200, "user_fail_rate_7d": 0.03,
                        "user_last_failed": 0, "user_hours_since_known": 0.5, "group_sub_7d": 150,
                        "group_known_7d": 150, "group_fail_rate_7d": 0.01, "group_last_failed": 0,
                        "group_hours_since_known": 0.5},
        },
    },
}

app = FastAPI(
    title="ComputeGuard Predict",
    description="Predicts at submission time whether a GPU cluster job will fail. "
                "Trained on the Alibaba PAI GPU cluster trace 2020.",
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError) -> Response:
    """HTTP 422 that names the problems (at most MAX_ERRORS_SHOWN) without repeating a rejected value.

    FastAPI's default answer echoes the input. That cannot be written as JSON when the input is
    NaN, Infinity or a string with broken Unicode, and the caller would get a 500 instead.
    """
    errors = error.errors()
    detail = [{"type": e["type"], "loc": [p if isinstance(p, int) else str(p)[:MAX_NAME_SHOWN] for p in e["loc"]],
               "msg": e["msg"]} for e in errors[:MAX_ERRORS_SHOWN]]
    if len(errors) > MAX_ERRORS_SHOWN:
        detail.append({"type": "more_errors", "loc": ["body"],
                       "msg": f"{len(errors) - MAX_ERRORS_SHOWN} more errors are not shown"})
    return Response(json.dumps({"detail": detail}, ensure_ascii=True), status_code=422, media_type="application/json")


def known_spelling(kind: str, value: str | None) -> str | None:
    """Spell a categorical input the way the model was trained on it ("t4" -> "T4").

    Empty and "none" in any spelling mean "not specified". A value the model does not know is
    returned unchanged, so that it is scored exactly as the training pipeline scores it.
    """
    text = (value or "").strip()
    if not text or text.casefold() == "none":
        return None
    return KNOWN_SPELLING[kind].get(text.casefold(), text)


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
        for entity, names in HISTORY_FEATURES.items():
            sent = sum(name in job.history for name in names)
            if sent == len(names):
                source[entity] = "request"
            elif sent:  # a partial set: say what filled the gaps
                source[entity] = "request + " + ("snapshot" if source[entity] == "snapshot" else "default")
    for shorter, longer in NESTED_COUNTERS:
        if history[shorter] > history[longer]:
            message = (f"{shorter} ({history[shorter]:.15g}) cannot be larger than {longer} ({history[longer]:.15g}); "
                       "send the complete history of the user")
            raise HTTPException(422, detail=[{"type": "inconsistent_history", "loc": ["body", "history"],
                                              "msg": message}])
    return history, source


def score_job(job: JobRequest) -> tuple[Prediction, pd.DataFrame]:
    """The prediction for a job and the one-row feature frame it was computed from."""
    history, source = lookup_history(job)
    tasks = [  # the trace's units: plan_cpu and plan_gpu are percentages of one core / one GPU
        {"task_name": known_spelling("role", t.role) or t.role, "inst_num": t.instances,
         "plan_cpu": t.cpu_cores * 100.0, "plan_mem": t.memory_gb, "plan_gpu": t.gpus * 100.0}
        for t in job.tasks
    ]
    roles = [task["task_name"] for task in tasks]
    if len(set(roles)) < len(roles):  # the trace has one row per role; n_tasks would count the copies
        raise HTTPException(422, detail=[{"type": "repeated_role", "loc": ["body", "tasks"],
                                          "msg": "the same role is listed more than once; "
                                                 "send one task per role and use 'instances' for its copies"}])
    X = F.features_for_request(tasks, known_spelling("gpu_type_spec", job.gpu_type_spec),
                               known_spelling("workload", job.workload), history)
    unknown = [name for name in F.CATEGORICAL_FEATURES if X.loc[0, name] not in FITTED_CATEGORIES[name]]
    probability = float(PIPELINE.predict_proba(X)[0, 1])
    risk = "high" if probability >= max(HIGH_RISK, THRESHOLD) else "elevated" if probability >= THRESHOLD else "low"
    prediction = Prediction(failure_probability=round(probability, 6), flagged=probability >= THRESHOLD,
                            risk_level=risk, threshold=THRESHOLD, history_source=source, unknown_inputs=unknown)
    return prediction, X


def predict_job(job: JobRequest) -> Prediction:
    return score_job(job)[0]


def log_request(endpoint: str, job: JobRequest, prediction: Prediction) -> None:
    """Hand the outcome to the optional request log. It stores no ids and never raises."""
    request_log.record(endpoint, prediction.model_dump(), tasks=len(job.tasks),
                       instances=sum(task.instances for task in job.tasks),
                       gpus=sum(task.instances * task.gpus for task in job.tasks))


def explain_job(job: JobRequest) -> Explanation:
    prediction, X = score_job(job)
    base, parts = E.contributions(PIPELINE, X)
    log_odds = base + sum(part["contribution"] for part in parts)
    return Explanation(prediction=prediction, base_log_odds=round(base, 6), log_odds=round(log_odds, 6),
                       contributions=[Contribution(**part) for part in parts])


@app.get("/", summary="Service information")
def root() -> dict:
    return {
        "service": "ComputeGuard Predict: GPU job failure prediction",
        "docs": "/docs",
        "ui": "/ui",
        "predict": "POST /predict",
        "explain": "POST /explain",
        "model_info": "/model-info",
        "recent_requests": "/recent-requests",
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
    prediction = predict_job(job)
    log_request("predict", job, prediction)
    return prediction


@app.post("/explain", summary="Failure probability and what drives it, feature by feature")
def explain(job: Annotated[JobRequest, Body(openapi_examples=EXAMPLES)]) -> Explanation:
    explanation = explain_job(job)
    log_request("explain", job, explanation.prediction)
    return explanation


@app.get("/recent-requests", summary="The newest predictions of this service, if it keeps a request log")
def recent_requests(limit: int = 20) -> dict:
    """Outcome and coarse facts of the latest requests; no user or group ids are stored.

    The log is optional (see request_log.py): without it the answer is {"enabled": false}.
    """
    return request_log.recent(limit)


@app.get("/model-info", summary="Validation and test metrics stored with the model")
def model_info() -> dict:
    """What train.py measured for the model that is being served (read from model/model.bin)."""
    return {
        "model": METADATA["model"],
        "params": METADATA["params"],
        "trained_at": METADATA["trained_at"],
        "train_weeks": METADATA["train_weeks"],
        "test_weeks": METADATA["test_weeks"],
        "train_jobs": METADATA["train_jobs"],
        "features": len(METADATA["features"]),
        "threshold": THRESHOLD,
        "fn_cost": METADATA["fn_cost"],
        "fail_lag_hours": METADATA["fail_lag_hours"],
        "cross_validation": METADATA["cross_validation"],
        "test": METADATA["test"],
        "snapshot": METADATA["snapshot"],
    }


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def ui() -> str:
    """A page for people: fill in a job, see its risk and what drives it, and a model dashboard."""
    return UI_PAGE
