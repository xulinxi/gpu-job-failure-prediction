"""Tests of the explanation endpoint, the model-info endpoint and the page for people (/ui)."""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import explain as E
import features as F
import predict

client = TestClient(predict.app)
ROOT = Path(__file__).resolve().parent.parent
JOBS = {name: example["value"] for name, example in predict.EXAMPLES.items()}
JOBS["unknown_everything"] = {
    "tasks": [{"role": "a-role-nobody-trained-on", "instances": 3, "cpu_cores": 2, "memory_gb": 4, "gpus": 0.25}],
    "gpu_type_spec": "H100", "workload": "a-new-workload",
}
JOBS["partial_history"] = {
    "user": "someone", "tasks": [{"role": "worker", "cpu_cores": 64, "memory_gb": 512, "gpus": 8}],
    "gpu_type_spec": "v100", "history": {"group_sub_7d": 20, "group_known_7d": 20, "group_fail_rate_7d": 0.9,
                                           "group_last_failed": 1, "group_hours_since_known": 1},
}


@pytest.mark.parametrize("name", sorted(JOBS))
def test_contributions_add_up_to_the_models_own_log_odds(name):
    """The split is exact: intercept + all contributions = the log-odds scikit-learn predicts."""
    job = predict.JobRequest(**JOBS[name])
    prediction, X = predict.score_job(job)
    base, parts = E.contributions(predict.PIPELINE, X)
    probability = float(predict.PIPELINE.predict_proba(X)[0, 1])
    expected = math.log(probability / (1 - probability))
    assert base + sum(part["contribution"] for part in parts) == pytest.approx(expected, abs=1e-4)
    assert prediction.failure_probability == round(probability, 6)


@pytest.mark.parametrize("name", sorted(JOBS))
def test_explain_gives_the_same_prediction_as_predict(name):
    explained = client.post("/explain", json=JOBS[name])
    assert explained.status_code == 200
    body = explained.json()
    assert body["prediction"] == client.post("/predict", json=JOBS[name]).json()
    assert 1 / (1 + math.exp(-body["log_odds"])) == pytest.approx(body["prediction"]["failure_probability"], abs=1e-5)
    assert body["base_log_odds"] + sum(c["contribution"] for c in body["contributions"]) == \
        pytest.approx(body["log_odds"], abs=1e-5)


def test_every_model_feature_is_explained_once_largest_first():
    body = client.post("/explain", json=JOBS["failing_group"]).json()
    names = [c["feature"] for c in body["contributions"]]
    assert sorted(names) == sorted(predict.METADATA["features"]) and len(names) == 27
    sizes = [abs(c["contribution"]) for c in body["contributions"]]
    assert sizes == sorted(sizes, reverse=True)
    assert all(c["label"] == E.FEATURE_LABELS[c["feature"]] for c in body["contributions"])
    assert set(E.FEATURE_LABELS) == set(F.NUMERIC_FEATURES) | set(F.CATEGORICAL_FEATURES)


def test_a_failing_group_is_explained_by_its_history_and_a_healthy_one_too():
    failing = {c["feature"]: c["contribution"] for c in client.post("/explain", json=JOBS["failing_group"]).json()["contributions"]}
    healthy = {c["feature"]: c["contribution"] for c in client.post("/explain", json=JOBS["healthy_group"]).json()["contributions"]}
    assert failing["group_fail_rate_7d"] > 1 and failing["group_last_failed"] > 0
    assert healthy["group_fail_rate_7d"] < 0 and healthy["group_last_failed"] < 0


def test_a_category_the_model_never_saw_is_scored_as_the_infrequent_category():
    """Unseen values get the coefficient of the encoder's shared "infrequent" column, or 0 without one."""
    body = client.post("/explain", json=JOBS["unknown_everything"]).json()
    by_name = {c["feature"]: c for c in body["contributions"]}
    assert set(body["prediction"]["unknown_inputs"]) == {"roles", "gpu_type_spec", "workload"}
    preprocessor, model = predict.PIPELINE.steps[0][1], predict.PIPELINE.steps[-1][1]
    coefficient = dict(zip(preprocessor.get_feature_names_out(), model.coef_[0]))
    for name in ("roles", "gpu_type_spec", "workload"):
        expected = coefficient.get(f"{name}_infrequent_sklearn", 0.0)
        assert by_name[name]["contribution"] == pytest.approx(expected, abs=1e-6)
    assert by_name["gpu_type_spec"]["value"] == "H100"


def test_an_average_numeric_value_contributes_nothing():
    """A numeric feature at its training mean (after the model's own transformation) adds 0."""
    preprocessor = predict.PIPELINE.steps[0][1]
    X = F.features_for_request([{"task_name": "worker", "inst_num": 1, "plan_cpu": 600.0, "plan_mem": 29.3,
                                 "plan_gpu": 50.0}], None, None, F.default_history())
    scaler = preprocessor.named_transformers_["plain"]
    plain = next(columns for name, _, columns in preprocessor.transformers_ if name == "plain")
    for column, mean in zip(plain, scaler.mean_):
        X.loc[0, column] = mean
    _, parts = E.contributions(predict.PIPELINE, X)
    by_name = {part["feature"]: part["contribution"] for part in parts}
    assert all(abs(by_name[column]) < 1e-6 for column in plain)


def test_contributions_explain_one_job_at_a_time():
    _, X = predict.score_job(predict.JobRequest(**JOBS["new_user"]))
    with pytest.raises(ValueError):
        E.contributions(predict.PIPELINE, X.iloc[:0])


@pytest.mark.parametrize("bad", [
    {"tasks": []},
    {"tasks": [{"role": "worker", "cpu_cores": float("nan"), "memory_gb": 1}]},
    {"tasks": [{"role": "ps+worker", "cpu_cores": 1, "memory_gb": 1}]},
    {"tasks": [{"role": "worker", "cpu_cores": 1, "memory_gb": 1}, {"role": "WORKER", "cpu_cores": 1, "memory_gb": 1}]},
    {"tasks": [{"role": "worker", "cpu_cores": 1, "memory_gb": 1}], "history": {"user_sub_1h": 5, "user_sub_1d": 1}},
])
def test_explain_rejects_what_predict_rejects(bad):
    body = json.dumps(bad)  # json.dumps writes NaN, which the service must reject, not crash on
    headers = {"Content-Type": "application/json"}
    explained = client.post("/explain", content=body, headers=headers)
    assert explained.status_code == 422
    assert explained.status_code == client.post("/predict", content=body, headers=headers).status_code


def test_model_info_shows_the_metrics_that_training_saved():
    info = client.get("/model-info").json()
    saved = json.loads((ROOT / "model" / "metrics.json").read_text())
    assert info["threshold"] == saved["threshold"] == predict.THRESHOLD
    assert info["cross_validation"] == saved["cross_validation"]
    assert info["test"] == saved["test"]
    assert info["features"] == 27 and info["model"] == "logistic regression"
    assert np.isfinite(info["test"]["week_7_normal"]["auc"])


def test_root_points_to_the_new_routes():
    info = client.get("/").json()
    assert info["ui"] == "/ui" and info["explain"] == "POST /explain" and info["model_info"] == "/model-info"


def test_the_page_is_self_contained_and_talks_to_this_service_only():
    response = client.get("/ui")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/html")
    page = response.text
    assert page == (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://", page)            # no scripts, fonts or styles from other hosts
    assert not re.search(r"<(script|link|img)[^>]*\ssrc=|<link", page)
    assert "innerHTML" not in page                       # answers are written as text, never as markup
    for route in ('"/explain"', '"/openapi.json"', '"/model-info"'):
        assert route in page
    assert "/ui" not in client.get("/openapi.json").json()["paths"]


def test_the_page_lists_the_history_features_and_defaults_of_the_service():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    block = re.search(r"const NEUTRAL = \{(.*?)\};", page, re.S).group(1)
    neutral = {key: float(value) for key, value in re.findall(r"(\w+): ([0-9.]+)", block)}
    assert neutral == F.default_history()
    listed = re.findall(r'\["((?:user|group)_\w+)", "', page)
    assert listed == F.HISTORY_NUMERIC
