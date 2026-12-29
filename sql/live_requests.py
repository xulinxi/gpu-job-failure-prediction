"""The request log of the live service, analysed in SQL.

    uv run python sql/live_requests.py          # needs AWS credentials; reads the DynamoDB table

With a session from `aws login`, pass it on first (boto3 reads it from the environment):
    eval "$(aws configure export-credentials --format env)"

Reads all rows of the log table (a few dozen to a few thousand), loads them into DuckDB and
runs sql/live_requests.sql. Read the result with care: nearly all traffic of this service is the
project's own smoke tests and checks, which send the same example jobs again and again. It
shows that the path from a live request to a SQL result works, not how real users behave.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = ["time", "endpoint", "failure_probability", "flagged", "risk_level", "user_history", "group_history",
           "tasks", "instances", "gpus"]


def fetch(table_name: str, region: str) -> pd.DataFrame:
    import boto3

    table = boto3.resource("dynamodb", region_name=region).Table(table_name)
    items, page = [], table.scan()
    items += page["Items"]
    while "LastEvaluatedKey" in page:
        page = table.scan(ExclusiveStartKey=page["LastEvaluatedKey"])
        items += page["Items"]
    return to_frame(items)


def to_frame(items: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(items, columns=COLUMNS)
    for column in ("failure_probability", "gpus"):
        frame[column] = frame[column].astype(float)
    for column in ("tasks", "instances"):
        frame[column] = frame[column].astype(int)
    frame["flagged"] = frame["flagged"].astype(bool)
    return frame


def analyse(requests: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("requests", requests)
    return con.execute((HERE / "live_requests.sql").read_text()).df()


def to_markdown(result: pd.DataFrame, rows: int, generated: str) -> str:
    lines = ["# The live request log in SQL", "",
             f"Written by `sql/live_requests.py` on {generated} from {rows:,} logged predictions "
             "(query: `sql/live_requests.sql`). Nearly all of them are the project's own smoke tests and checks: "
             "this shows the pipeline works, it says nothing about real users.", "",
             "| " + " | ".join(result.columns) + " |", "|" + "---|" * len(result.columns)]
    for row in result.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v)[:10] if hasattr(v, "year") else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", default="computeguard-predict-requests")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--output", default=str(HERE / "live_requests_report.md"))
    args = parser.parse_args()
    requests = fetch(args.table, args.region)
    text = to_markdown(analyse(requests), len(requests), dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"))
    Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
