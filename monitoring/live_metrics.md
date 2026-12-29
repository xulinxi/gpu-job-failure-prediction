# Live service: the last 7 days

Written by `monitoring/live_metrics.py` on 2026-12-29 from the CloudWatch metrics of the function URL of `computeguard-predict`. Times are what the caller waited, in milliseconds; days are UTC.

| Day | Requests | 4xx | 5xx | Median ms | p95 ms | Slowest ms |
|---|---|---|---|---|---|---|
| 2026-12-23 | 0 | 0 | 0 |  |  |  |
| 2026-12-24 | 0 | 0 | 0 |  |  |  |
| 2026-12-25 | 0 | 0 | 0 |  |  |  |
| 2026-12-26 | 0 | 0 | 0 |  |  |  |
| 2026-12-27 | 0 | 0 | 0 |  |  |  |
| 2026-12-28 | 24 | 0 | 0 | 23 | 3,966 | 20,184 |
| 2026-12-29 | 138 | 4 | 0 | 74 | 4,853 | 29,450 |

Total: 162 requests, 0 answered with a server error (rate 0.00%), 4 rejected as invalid (4xx). The slowest answers are first requests after a deployment or an idle period. Most of this traffic is the project's own smoke tests and checks, not users.
