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
UNKNOWN = {"user": "default (unknown user)", "group": "default (unknown group)"}


def ask(**extra):
    """Answer for the small job with extra request fields."""
    return client.post("/predict", json={**SMALL_JOB, **extra}).json()


def with_roles(*roles):
    """Answer for a job with one task of the small job's size per role."""
    return client.post("/predict", json={"tasks": [{**SMALL_JOB["tasks"][0], "role": role} for role in roles]}).json()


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
    assert body["history_source"] == UNKNOWN


# The numbers are the ones README section 7 and /docs give for the committed model. train.py rewrites the model and
# the fixtures but not these numbers, hence the tolerance: a retrain on other hardware may move the last digits.
@pytest.mark.documented
@pytest.mark.parametrize("name, probability, flagged, risk, source", [
    ("new_user", 0.324317, True, "elevated", UNKNOWN),
    ("failing_group", 0.984116, True, "high", {"user": "request", "group": "request"}),
    ("healthy_group", 0.013302, False, "low", {"user": "request", "group": "request"}),
])
def test_documented_examples_give_the_documented_answers(name, probability, flagged, risk, source):
    response = client.post("/predict", json=predict.EXAMPLES[name]["value"])
    assert response.status_code == 200
    body = response.json()
    assert body["failure_probability"] == pytest.approx(probability, abs=1e-4)
    assert body["failure_probability"] == round(body["failure_probability"], 6)     # six decimals, as documented
    assert (body["flagged"], body["risk_level"], body["unknown_inputs"]) == (flagged, risk, [])
    assert body["history_source"] == source


def test_readme_example_without_its_history():
    """README section 7: without `history` the failing-group job is scored as an unknown user and group."""
    job = {key: value for key, value in predict.EXAMPLES["failing_group"]["value"].items() if key != "history"}
    body = client.post("/predict", json=job).json()
    assert body["failure_probability"] == pytest.approx(0.443082, abs=1e-4)
    assert body["risk_level"] == "elevated" and body["history_source"] == UNKNOWN


def test_openapi_schema_is_generated_with_the_examples():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    examples = response.json()["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert {name: example["value"] for name, example in examples.items()} == \
           {name: example["value"] for name, example in predict.EXAMPLES.items()}


def full_history(known: int, failures: int) -> dict[str, float]:
    """All 14 history features of a user and a group whose last ``known`` jobs ended ``failures`` times in failure."""
    rate = (failures + F.PRIOR_STRENGTH * F.PRIOR_FAIL_RATE) / (known + F.PRIOR_STRENGTH)
    last_failed = 1.0 if failures else 0.0
    return {"user_sub_1h": 2, "user_sub_1d": known, "user_sub_7d": known, "user_known_1d": known,
            "user_fail_rate_1d": rate, "user_known_7d": known, "user_fail_rate_7d": rate,
            "user_last_failed": last_failed, "user_hours_since_known": 0.5, "group_sub_7d": known,
            "group_known_7d": known, "group_fail_rate_7d": rate, "group_last_failed": last_failed,
            "group_hours_since_known": 0.5}


def test_history_moves_the_prediction_in_the_right_direction():
    assert set(full_history(20, 20)) == set(F.HISTORY_NUMERIC)
    p_bad = client.post("/predict", json={**SMALL_JOB, "history": full_history(20, 20)}).json()
    p_good = client.post("/predict", json={**SMALL_JOB, "history": full_history(20, 0)}).json()
    assert p_bad["failure_probability"] > 0.5 > p_good["failure_probability"]
    assert p_bad["flagged"] and not p_good["flagged"]
    assert p_bad["history_source"] == {"user": "request", "group": "request"}


def test_partial_history_is_labelled_as_mixed():
    """Sending some features of a user or group does not hide where the others came from."""
    case = CASES["snapshot"][0]["request"]
    stored = predict.HISTORY["user"][case["user"]]["user_sub_1h"]
    same = client.post("/predict", json={**case, "history": {"user_sub_1h": stored}}).json()
    assert same["history_source"] == {"user": "request + snapshot", "group": "snapshot"}
    assert same["failure_probability"] == pytest.approx(CASES["snapshot"][0]["expected_probability"], abs=2e-6)

    unknown = client.post("/predict", json={"user": "someone-new", **SMALL_JOB,
                                            "history": {"group_fail_rate_7d": 0.5}}).json()
    assert unknown["history_source"] == {"user": "default (unknown user)", "group": "request + default"}


def test_stale_history_is_encoded_as_in_training():
    """7 days or more since the last known outcome means 'nothing known': 168 hours and the prior."""
    baseline = client.post("/predict", json=SMALL_JOB).json()["failure_probability"]
    for history in ({"user_hours_since_known": 400}, {"group_hours_since_known": 8760},
                    {"user_last_failed": 1, "user_hours_since_known": 400},
                    {"user_last_failed": 1}):                       # hours not sent: the default is 168
        assert client.post("/predict", json={**SMALL_JOB, "history": history}).json()["failure_probability"] == baseline

    def recent(last_failed):                                        # below 168 hours the last outcome is used
        history = {"user_last_failed": last_failed, "user_hours_since_known": 0.5}
        return client.post("/predict", json={**SMALL_JOB, "history": history}).json()["failure_probability"]

    assert recent(1) > recent(0)


@pytest.mark.parametrize("history", [
    {"user_sub_1h": 5, "user_sub_1d": 2, "user_sub_7d": 9},         # more in the last hour than in the last day
    {"user_sub_1d": 50, "user_sub_7d": 2},
    {"user_known_1d": 50},                                          # user_known_7d is left at its default 0
])
def test_contradictory_counters_are_rejected(history):
    response = client.post("/predict", json={**SMALL_JOB, "history": history})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "inconsistent_history"


def test_spelling_of_categorical_inputs():
    plain = ask()
    assert plain["unknown_inputs"] == []
    for same_as_missing in ("none", "NONE", "None", "", "  "):
        assert ask(gpu_type_spec=same_as_missing)["failure_probability"] == plain["failure_probability"]
        assert ask(workload=same_as_missing)["failure_probability"] == plain["failure_probability"]

    t4 = ask(gpu_type_spec="T4")
    assert t4["unknown_inputs"] == [] and t4["failure_probability"] != plain["failure_probability"]
    assert ask(gpu_type_spec="t4") == t4 and ask(gpu_type_spec=" T4 ") == t4
    assert ask(workload="BERT") == ask(workload="bert")
    assert with_roles("WORKER") == plain


def test_role_spelling_is_matched_per_task_in_a_multi_role_job():
    assert with_roles("PS", "Worker") == with_roles("ps", "worker")
    assert with_roles("ps", "worker")["unknown_inputs"] == []


def test_values_the_model_has_never_seen_are_reported():
    assert ask(gpu_type_spec="A100")["unknown_inputs"] == ["gpu_type_spec"]
    assert ask(workload="llm-finetune")["unknown_inputs"] == ["workload"]
    new_role = {"tasks": [{**SMALL_JOB["tasks"][0], "role": "brand-new-role"}]}
    body = client.post("/predict", json={**new_role, "gpu_type_spec": "A100"}).json()
    assert body["unknown_inputs"] == ["roles", "gpu_type_spec"] and 0 < body["failure_probability"] < 1


def test_unseen_values_are_scored_as_the_pipeline_scores_them():
    def offline(role="worker", gpu=None, workload=None):
        task = [{"task_name": role, "inst_num": 1, "plan_cpu": 600.0, "plan_mem": 29.3, "plan_gpu": 50.0}]
        return predict.PIPELINE.predict_proba(F.features_for_request(task, gpu, workload, {}))[0, 1]

    unseen = [(ask(gpu_type_spec="A100"), offline(gpu="A100")),
              (ask(workload="llm-finetune"), offline(workload="llm-finetune")),
              (with_roles("brand-new-role"), offline(role="brand-new-role"))]
    for online, expected in unseen:
        assert online["failure_probability"] == pytest.approx(expected, abs=2e-6)
        assert online["failure_probability"] != ask()["failure_probability"]     # and not as the known value


def test_rare_but_seen_values_are_not_reported_and_part_only_roles_are():
    assert ask(workload="vgg")["unknown_inputs"] == []              # pooled as rare in training, but seen
    assert with_roles("chief", "ps", "worker")["unknown_inputs"] == []
    assert with_roles("ps")["unknown_inputs"] == ["roles"]          # "ps" was only ever seen together with other roles


def test_trained_categories_do_not_differ_only_by_case():
    """known_spelling matches without regard to case, so the model must not hold two values that differ only by case."""
    parts = {part for signature in predict.FITTED_CATEGORIES["roles"] for part in signature.split("+")}
    for values in (parts, predict.FITTED_CATEGORIES["gpu_type_spec"], predict.FITTED_CATEGORIES["workload"]):
        assert len({value.casefold() for value in values}) == len(set(values))


@pytest.mark.parametrize("roles", [
    ["ps+worker"],                       # a joined signature instead of one task per role
    ["worker", "worker"],                # the same role twice
    ["worker", " Worker "],              # ... also when the spelling differs
])
def test_one_task_per_role(roles):
    response = client.post("/predict", json={"tasks": [{**SMALL_JOB["tasks"][0], "role": role} for role in roles]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:2] == ["body", "tasks"]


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


@pytest.mark.parametrize("history", [
    {"group_sub_7d": -1},                # negative count (a group counter: no nested-window check can catch it)
    {"user_fail_rate_7d": -0.1},         # negative rate
    {"user_last_failed": 2},             # a flag above 1
    {"group_sub_7d": 10_000_001},        # above the documented bound
])
def test_history_values_outside_the_documented_range_are_rejected(history):
    assert client.post("/predict", json={**SMALL_JOB, "history": history}).status_code == 422


def test_history_values_on_the_bounds_are_accepted():
    history = {"group_sub_7d": 10_000_000, "group_known_7d": 0, "user_fail_rate_7d": 1, "user_last_failed": 1}
    assert client.post("/predict", json={**SMALL_JOB, "history": history}).status_code == 200


def test_the_422_answer_stays_small():
    """Field names come from the caller: the answer shows a limited number of problems and shortens long names."""
    many = client.post("/predict", json={**SMALL_JOB, **{f"extra_{i}": 1 for i in range(500)}})
    assert many.status_code == 422
    detail = many.json()["detail"]
    assert len(detail) == predict.MAX_ERRORS_SHOWN + 1 and detail[-1]["type"] == "more_errors"
    long_name = client.post("/predict", json={**SMALL_JOB, "history": {"x" * 5000: 1}})
    assert long_name.status_code == 422 and len(long_name.content) < 1000
    assert "group_hours_since_known" in long_name.json()["detail"][0]["msg"]     # the allowed names are still shown
    long_field = client.post("/predict", json={**SMALL_JOB, "y" * 5000: 1})
    assert long_field.status_code == 422 and len(long_field.content) < 1000


def test_inconsistent_history_message_shows_both_numbers():
    response = client.post("/predict", json={**SMALL_JOB, "history": {"user_sub_1d": 1234567, "user_sub_7d": 1234566}})
    assert response.status_code == 422
    assert "1234567" in response.json()["detail"][0]["msg"] and "1234566" in response.json()["detail"][0]["msg"]


TASK = '{"role": "worker", "instances": 1, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 0.5}'


@pytest.mark.parametrize("body", [
    '{"tasks": [%s], "history": {"user_fail_rate_7d": NaN}}' % TASK,
    '{"tasks": [%s], "history": {"user_sub_7d": Infinity}}' % TASK,
    '{"tasks": [%s], "history": {"user_sub_7d": -Infinity}}' % TASK,
    '{"tasks": [%s], "history": {"user_sub_7d": 1e400}}' % TASK,                     # too large for a float
    '{"tasks": [%s], "history": {"user_sub_7d": 1e308}}' % TASK,                     # finite but absurd
    '{"tasks": [%s], "history": {"user_fail_rate_7d": "nan"}}' % TASK,
    '{"tasks": [%s], "history": {"user_\\ud800": 1}}' % TASK,                        # broken Unicode in a key
    '{"tasks": [{"role": "worker", "instances": 1, "cpu_cores": NaN, "memory_gb": 8}]}',
    '{"tasks": [{"role": "worker", "instances": 1, "cpu_cores": 4, "memory_gb": Infinity}]}',
    '{"tasks": [{"role": "worker", "instances": NaN, "cpu_cores": 4, "memory_gb": 8}]}',
    '{"tasks": [{"role": "worker", "instances": 1, "cpu_cores": 4, "memory_gb": 8, "gpus": 1e400}]}',
    '{"tasks": [{"role": "\\ud800", "instances": 1, "cpu_cores": 4, "memory_gb": 8}]}',  # broken Unicode in a value
    '{"user": "\\udfff", "tasks": [%s]}' % TASK,
    '{"tasks": [%s], "workload": "\\ud83d"}' % TASK,
    '{"tasks": [%s]' % TASK,                                                         # not JSON at all
])
def test_malformed_values_get_a_readable_422(body):
    """NaN, Infinity, oversized numbers and broken Unicode must be refused, not crash the service."""
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    detail = response.json()["detail"]                              # the answer itself is valid JSON
    assert detail and all(set(error) == {"type", "loc", "msg"} for error in detail)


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
