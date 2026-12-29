"""Optional log of the predictions the live service has made, kept in a DynamoDB table.

The model was trained on a recorded trace; this log is the first piece of what monitoring a
running service needs: what did it actually answer, and how often did it flag a job?

It is off unless the environment variable REQUEST_LOG_TABLE names a table (deploy/deploy.sh
creates the table and sets the variable). Rules it follows:

  * It never changes an answer and never fails a request: every error is caught and printed,
    the calls have short timeouts and are not retried.
  * It stores no identifiers. The service has a public URL, so the user and group ids of a
    request, free text and network addresses are not written; only the outcome and coarse
    facts about the request are.
  * Items expire after RETENTION_DAYS (DynamoDB time-to-live).

Table layout: partition key "pk" (always "prediction"), sort key "sk" (UTC time plus a random
suffix), so the newest items are one query away.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal

TABLE_NAME = os.environ.get("REQUEST_LOG_TABLE", "").strip()
RETENTION_DAYS = 30
PARTITION = "prediction"
MAX_RECENT = 50

_table = None          # created on first use; tests replace it with a fake


def enabled() -> bool:
    return bool(TABLE_NAME) or _table is not None


def table():
    """The DynamoDB table. boto3 is imported here, on first use, to keep the start-up fast."""
    global _table
    if _table is None:
        import boto3
        from botocore.config import Config

        config = Config(connect_timeout=1, read_timeout=2, retries={"max_attempts": 1})
        _table = boto3.resource("dynamodb", config=config).Table(TABLE_NAME)
    return _table


def record(endpoint: str, prediction: dict, tasks: int, instances: int, gpus: float) -> None:
    """Write one prediction. Never raises."""
    if not enabled():
        return
    try:
        now = datetime.now(timezone.utc)
        table().put_item(Item={
            "pk": PARTITION,
            "sk": now.strftime("%Y-%m-%dT%H:%M:%S.%f") + "#" + uuid.uuid4().hex[:8],
            "time": now.isoformat(timespec="seconds"),
            "endpoint": endpoint,
            "failure_probability": Decimal(str(round(float(prediction["failure_probability"]), 6))),
            "flagged": bool(prediction["flagged"]),
            "risk_level": str(prediction["risk_level"]),
            "user_history": str(prediction["history_source"].get("user", "")),
            "group_history": str(prediction["history_source"].get("group", "")),
            "tasks": int(tasks),
            "instances": int(instances),
            "gpus": Decimal(str(round(float(gpus), 3))),
            "expires_at": int(time.time()) + RETENTION_DAYS * 86400,
        })
    except Exception as problem:   # noqa: BLE001 - logging must never break a prediction
        print(f"request log: could not write ({type(problem).__name__}: {problem})")


def recent(limit: int = 20) -> dict:
    """The newest logged predictions and a summary of them. Never raises."""
    if not enabled():
        return {"enabled": False, "items": [], "summary": None}
    try:
        from boto3.dynamodb.conditions import Key

        limit = max(1, min(int(limit), MAX_RECENT))
        answer = table().query(KeyConditionExpression=Key("pk").eq(PARTITION), ScanIndexForward=False, Limit=limit)
        items = [{
            "time": str(item.get("time", "")),
            "endpoint": str(item.get("endpoint", "")),
            "failure_probability": float(item.get("failure_probability", 0)),
            "flagged": bool(item.get("flagged", False)),
            "risk_level": str(item.get("risk_level", "")),
            "user_history": str(item.get("user_history", "")),
            "group_history": str(item.get("group_history", "")),
            "tasks": int(item.get("tasks", 0)),
            "instances": int(item.get("instances", 0)),
            "gpus": float(item.get("gpus", 0)),
        } for item in answer.get("Items", [])]
    except Exception as problem:   # noqa: BLE001
        print(f"request log: could not read ({type(problem).__name__}: {problem})")
        return {"enabled": True, "items": [], "summary": None, "error": "the request log could not be read"}
    summary = None
    if items:
        summary = {
            "requests": len(items),
            "flagged_share": sum(item["flagged"] for item in items) / len(items),
            "mean_probability": sum(item["failure_probability"] for item in items) / len(items),
            "newest": items[0]["time"],
            "oldest": items[-1]["time"],
        }
    return {"enabled": True, "items": items, "summary": summary, "retention_days": RETENTION_DAYS}
