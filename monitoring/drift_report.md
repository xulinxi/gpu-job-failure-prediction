# Drift report

Reference: training weeks 0 to 5. Decision threshold 0.16.
Written by `monitoring/drift.py`; do not edit by hand.

PSI levels: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 alert. Quality numbers of the
training weeks are in-sample; only the unseen weeks measure the model on new data.

| Week | Role | Jobs | Failure rate | Score PSI | Features on alert | ROC AUC | Flagged | Recall | Cost per 1,000 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | training | 86,783 | 16.0% | 0.066 (stable) | 1 | 0.897 | 26.9% | 82.1% | 281 |
| 1 | training | 87,343 | 18.1% | 0.065 (stable) | 2 | 0.890 | 27.4% | 79.9% | 311 |
| 2 | training | 114,269 | 30.9% | 0.129 (watch) | 0 | 0.952 | 39.8% | 92.3% | 233 |
| 3 | training | 95,720 | 14.0% | 0.072 (stable) | 1 | 0.885 | 22.1% | 76.4% | 279 |
| 4 | training | 99,501 | 20.6% | 0.002 (stable) | 0 | 0.912 | 29.9% | 84.2% | 288 |
| 5 | training | 120,876 | 21.5% | 0.019 (stable) | 5 | 0.908 | 31.3% | 85.8% | 281 |
| 6 | unseen | 191,793 | 50.7% | 0.720 (alert) | 16 | 0.961 | 58.8% | 94.6% | 245 |
| 7 | unseen | 113,887 | 17.5% | 0.036 (stable) | 5 | 0.854 | 29.6% | 76.0% | 374 |

## Largest feature shifts per week

| Week | Feature | PSI |
|---|---|---|
| 0 | `user_sub_1d` | 0.777 |
| 0 | `user_fail_rate_7d` | 0.244 |
| 0 | `user_known_1d` | 0.189 |
| 1 | `user_sub_1d` | 0.707 |
| 1 | `user_known_1d` | 0.297 |
| 1 | `user_fail_rate_7d` | 0.177 |
| 2 | `user_fail_rate_7d` | 0.186 |
| 2 | `user_known_7d` | 0.177 |
| 2 | `user_fail_rate_1d` | 0.157 |
| 3 | `user_fail_rate_7d` | 0.261 |
| 3 | `user_sub_1d` | 0.230 |
| 3 | `user_known_1d` | 0.229 |
| 4 | `user_known_7d` | 0.096 |
| 4 | `user_fail_rate_7d` | 0.078 |
| 4 | `user_sub_7d` | 0.056 |
| 5 | `user_sub_7d` | 0.981 |
| 5 | `user_known_7d` | 0.980 |
| 5 | `user_known_1d` | 0.423 |
| 6 | `user_sub_7d` | 1.744 |
| 6 | `user_known_7d` | 1.742 |
| 6 | `user_sub_1d` | 1.349 |
| 7 | `user_sub_7d` | 0.971 |
| 7 | `user_known_7d` | 0.961 |
| 7 | `user_known_1d` | 0.924 |
