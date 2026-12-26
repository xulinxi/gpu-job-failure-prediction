"""Tests for the web service. They use the committed model file and example cases, not the raw trace."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import features as F
import predict

client = TestClient(predict.app)
CASES = json.loads((Path(__file__).parent / "fixtures" / "api_cases.json").read_text())
SMALL_JOB = {"tasks": [{"role": "worker", "instances": 1, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 0.5}]}


def test_health_and_root():
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/").json()
    assert info["model"] == "logistic regression" and 0 < info["threshold"] < 1


def test_cold_start_request():
    response = client.post("/predict", json={"user": "someone-new", **SMALL_JOB})
    assert response.status_code == 200
    body = response.json()
    assert 0 < body["failure_probability"] < 1
    assert body["flagged"] == (body["failure_probability"] >= body["threshold"])
    assert body["risk_level"] in {"low", "elevated", "high"}
    assert body["history_source"] == {"user": "default (unknown user)", "group": "default (unknown group)"}


def test_history_moves_the_prediction_in_the_right_direction():
    bad = {"group_fail_rate_7d": 0.9, "group_last_failed": 1, "group_known_7d": 20, "group_sub_7d": 20,
           "user_fail_rate_7d": 0.8, "user_fail_rate_1d": 0.9, "user_last_failed": 1}
    good = {"group_fail_rate_7d": 0.02, "group_last_failed": 0, "group_known_7d": 20, "group_sub_7d": 20,
            "user_fail_rate_7d": 0.03, "user_fail_rate_1d": 0.03, "user_last_failed": 0}
    p_bad = client.post("/predict", json={**SMALL_JOB, "history": bad}).json()
    p_good = client.post("/predict", json={**SMALL_JOB, "history": good}).json()
    assert p_bad["failure_probability"] > 0.5 > p_good["failure_probability"]
    assert p_bad["flagged"] and p_bad["history_source"]["group"] == "request"


@pytest.mark.parametrize("payload", [
    {"tasks": []},                                                                        # no task
    {"tasks": [{"role": "worker", "cpu_cores": -1, "memory_gb": 8}]},                     # negative resources
    {"tasks": [{"role": "worker", "cpu_cores": 4}]},                                      # memory missing
    {"tasks": [{"role": "worker", "cpu_cores": 4, "memory_gb": 8, "gpu": 1}]},            # misspelled field
    {**SMALL_JOB, "history": {"end_time": 123.0}},                                        # not a history feature
    {**SMALL_JOB, "history": {"user_fail_rate_7d": 1.5}},                                 # a rate above 1
])
def test_invalid_requests_are_rejected(payload):
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("case", CASES["parity"])
def test_service_reproduces_offline_predictions(case):
    """Same job, same history: the service must return what the training pipeline computed offline."""
    body = client.post("/predict", json=case["request"]).json()
    assert body["failure_probability"] == pytest.approx(case["expected_probability"], abs=2e-6)


@pytest.mark.parametrize("case", CASES["snapshot"])
def test_service_finds_history_in_the_snapshot(case):
    body = client.post("/predict", json=case["request"]).json()
    assert body["history_source"] == {"user": "snapshot", "group": "snapshot"}
    assert body["failure_probability"] == pytest.approx(case["expected_probability"], abs=2e-6)


def test_model_file_matches_the_feature_code():
    assert predict.METADATA["features"] == F.ALL_FEATURES
    assert set(predict.HISTORY) == {"user", "group"}
