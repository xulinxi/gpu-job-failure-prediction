"""Summary of the live service from the metrics AWS records: requests, errors, answer time.

    uv run python monitoring/live_metrics.py --days 7      # needs AWS credentials

With a session from `aws login`, pass it on first (boto3 reads it from the environment):
    eval "$(aws configure export-credentials --format env)"

The same numbers as the CloudWatch dashboard created by deploy/monitoring.sh, as a table that
can be committed (the dashboard itself is only visible inside the AWS account).
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMESPACE = "AWS/Lambda"


def summarise(days: list[dict]) -> dict:
    """Totals over daily rows of {requests, client_errors, server_errors, p50_ms, p95_ms, max_ms}."""
    requests = sum(d["requests"] for d in days)
    errors = sum(d["server_errors"] for d in days)
    busy = [d for d in days if d["requests"]]
    return {"days_with_traffic": len(busy), "requests": int(requests), "server_errors": int(errors),
            "client_errors": int(sum(d["client_errors"] for d in days)),
            "server_error_rate": errors / requests if requests else None,
            "slowest_ms": max((d["max_ms"] for d in busy if d["max_ms"] is not None), default=None)}


def to_markdown(days: list[dict], function: str, generated: str) -> str:
    def ms(value):
        return "" if value is None else f"{value:,.0f}"

    total = summarise(days)
    rate = "n/a" if total["server_error_rate"] is None else f"{total['server_error_rate']:.2%}"
    lines = [f"# Live service: the last {len(days)} days", "",
             f"Written by `monitoring/live_metrics.py` on {generated} from the CloudWatch metrics of the function URL of "
             f"`{function}`. Times are what the caller waited, in milliseconds; days are UTC.", "",
             "| Day | Requests | 4xx | 5xx | Median ms | p95 ms | Slowest ms |", "|---|---|---|---|---|---|---|"]
    for d in days:
        lines.append(f"| {d['day']} | {d['requests']:,.0f} | {d['client_errors']:,.0f} | {d['server_errors']:,.0f} "
                     f"| {ms(d['p50_ms'])} | {ms(d['p95_ms'])} | {ms(d['max_ms'])} |")
    lines += ["", f"Total: {total['requests']:,} requests, {total['server_errors']} answered with a server error "
                  f"(rate {rate}), {total['client_errors']} rejected as invalid (4xx). The slowest answers are first "
                  "requests after a deployment or an idle period. Most of this traffic is the project's own smoke tests and checks, not users."]
    return "\n".join(lines) + "\n"


def fetch(function: str, days: int, region: str) -> list[dict]:
    import boto3

    cloudwatch = boto3.client("cloudwatch", region_name=region)
    end = dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(days=1)
    start = end - dt.timedelta(days=days)

    def series(metric: str, **statistic) -> dict:
        points = cloudwatch.get_metric_statistics(
            Namespace=NAMESPACE, MetricName=metric, Dimensions=[{"Name": "FunctionName", "Value": function}],
            StartTime=start, EndTime=end, Period=86400, **statistic)["Datapoints"]
        return {p["Timestamp"].astimezone(dt.timezone.utc).date().isoformat(): p for p in points}

    counts = {name: series(metric, Statistics=["Sum"]) for name, metric in
              (("requests", "UrlRequestCount"), ("client_errors", "Url4xxCount"), ("server_errors", "Url5xxCount"))}
    latency = series("UrlRequestLatency", ExtendedStatistics=["p50", "p95"])
    slowest = series("UrlRequestLatency", Statistics=["Maximum"])
    rows = []
    for offset in range(days):
        day = (start + dt.timedelta(days=offset)).date().isoformat()
        extended = latency.get(day, {}).get("ExtendedStatistics", {})
        rows.append({"day": day, **{name: counts[name].get(day, {}).get("Sum", 0.0) for name in counts},
                     "p50_ms": extended.get("p50"), "p95_ms": extended.get("p95"),
                     "max_ms": slowest.get(day, {}).get("Maximum")})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--function", default="computeguard-predict")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--output", default=str(ROOT / "monitoring" / "live_metrics.md"))
    args = parser.parse_args()
    text = to_markdown(fetch(args.function, args.days, args.region), args.function,
                       dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"))
    Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
