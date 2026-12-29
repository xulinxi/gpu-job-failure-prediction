"""Tests of the optional request log (request_log.py). A fake table stands in for DynamoDB."""

import json
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import predict
import request_log

CASES = json.loads((Path(__file__).parent / "fixtures" / "api_cases.json").read_text())
JOB = {"user": "someone-private", "group": "secret-project",
       "tasks": [{"role": "worker", "instances": 4, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 0.5}]}


class FakeTable:
    """Keeps items in memory; query returns them newest first, like the real sort key does."""

    def __init__(self, fail: bool = False):
        self.items, self.fail = [], fail

    def put_item(self, Item):
        if self.fail:
            raise RuntimeError("table unreachable")
        self.items.append(Item)

    def query(self, KeyConditionExpression, ScanIndexForward, Limit):
        if self.fail:
            raise RuntimeError("table unreachable")
        assert ScanIndexForward is False
        return {"Items": sorted(self.items, key=lambda item: item["sk"], reverse=True)[:Limit]}


@pytest.fixture
def client():
    return TestClient(predict.app)


@pytest.fixture
def fake(monkeypatch):
    table = FakeTable()
    monkeypatch.setattr(request_log, "_table", table)
    return table


def test_without_a_table_nothing_is_logged_and_the_service_says_so(client, monkeypatch):
    monkeypatch.setattr(request_log, "TABLE_NAME", "")
    monkeypatch.setattr(request_log, "_table", None)
    assert client.post("/predict", json=JOB).status_code == 200
    assert client.get("/recent-requests").json() == {"enabled": False, "items": [], "summary": None}


def test_the_answer_is_the_same_with_and_without_the_log(client, monkeypatch):
    monkeypatch.setattr(request_log, "TABLE_NAME", "")
    monkeypatch.setattr(request_log, "_table", None)
    plain = [client.post("/predict", json=case["request"]).content for case in CASES["parity"]]
    monkeypatch.setattr(request_log, "_table", FakeTable())
    logged = [client.post("/predict", json=case["request"]).content for case in CASES["parity"]]
    assert plain == logged
    assert len(request_log._table.items) == len(CASES["parity"])


def test_a_prediction_is_logged_without_any_identifier(client, fake):
    answer = client.post("/predict", json=JOB).json()
    (item,) = fake.items
    assert item["pk"] == "prediction" and item["endpoint"] == "predict"
    assert item["failure_probability"] == Decimal(str(answer["failure_probability"]))
    assert item["flagged"] is answer["flagged"] and item["risk_level"] == answer["risk_level"]
    assert (item["tasks"], item["instances"], item["gpus"]) == (1, 4, Decimal("2.0"))
    assert item["expires_at"] > 0
    stored = json.dumps(item, default=str)
    assert "someone-private" not in stored and "secret-project" not in stored
    assert set(item) == {"pk", "sk", "time", "endpoint", "failure_probability", "flagged", "risk_level", "user_history",
                         "group_history", "tasks", "instances", "gpus", "expires_at"}


def test_explain_is_logged_too_and_rejected_requests_are_not(client, fake):
    assert client.post("/explain", json=JOB).status_code == 200
    assert client.post("/predict", json={"tasks": []}).status_code == 422
    assert [item["endpoint"] for item in fake.items] == ["explain"]


def test_recent_requests_newest_first_with_a_summary(client, fake):
    for case in CASES["parity"][:5]:
        client.post("/predict", json=case["request"])
    answer = client.get("/recent-requests", params={"limit": 3}).json()
    assert answer["enabled"] is True and len(answer["items"]) == 3
    times = [item["time"] for item in answer["items"]]
    assert times == sorted(times, reverse=True)
    summary = answer["summary"]
    assert summary["requests"] == 3 and 0 <= summary["flagged_share"] <= 1
    assert summary["mean_probability"] == pytest.approx(sum(i["failure_probability"] for i in answer["items"]) / 3)
    assert "user" not in answer["items"][0] and "group" not in answer["items"][0]


def test_the_limit_is_bounded(client, fake):
    for _ in range(3):
        client.post("/predict", json=JOB)
    assert len(client.get("/recent-requests", params={"limit": 100000}).json()["items"]) == 3
    assert len(client.get("/recent-requests", params={"limit": -5}).json()["items"]) == 1
    assert client.get("/recent-requests", params={"limit": "many"}).status_code == 422


def test_a_broken_table_never_breaks_a_prediction(client, monkeypatch, capsys):
    monkeypatch.setattr(request_log, "_table", FakeTable(fail=True))
    expected = CASES["parity"][0]
    answer = client.post("/predict", json=expected["request"])
    assert answer.status_code == 200
    assert answer.json()["failure_probability"] == pytest.approx(expected["expected_probability"], abs=1e-6)
    assert "request log: could not write" in capsys.readouterr().out
    recent = client.get("/recent-requests")
    assert recent.status_code == 200 and recent.json()["items"] == [] and "error" in recent.json()


def test_the_page_shows_the_log_only_when_it_exists():
    page = (Path(__file__).parent.parent / "web" / "index.html").read_text()
    assert 'id="recent-card" hidden' in page and '"/recent-requests"' in page
    assert "if (!log.enabled) return;" in page
