# SQL analysis of the trace

Written by `sql/run.py` (DuckDB over the raw CSV files). Each section is one file in `sql/queries/`.

## 01_coverage

How many jobs are there, and how many can be used? (modelling period = weeks 0 to 7)

| jobs_in_modelling_period | without_final_status | pct_without_final_status | users |
|---|---|---|---|
| 968,259 | 57,591 | 5.9 | 1,386 |

## 02_failure_rate_per_week

Failure rate per week, with the change against the week before (window function).

| week | labelled_jobs | failure_rate_pct | change_in_points |
|---|---|---|---|
| 0 | 86,824 | 16 |  |
| 1 | 87,411 | 18.1 | 2.100 |
| 2 | 114,317 | 31 | 12.8 |
| 3 | 95,823 | 14.1 | -16.9 |
| 4 | 99,564 | 20.7 | 6.6 |
| 5 | 120,920 | 21.5 | 0.900 |
| 6 | 191,853 | 50.7 | 29.1 |
| 7 | 113,956 | 17.5 | -33.1 |

## 03_largest_users

How concentrated is the trace? Share of the jobs per user, largest first, with a running total.

| rank | user_prefix | jobs | pct_of_jobs | cumulative_pct | failure_rate_pct |
|---|---|---|---|---|---|
| 1 | 58540f | 268,632 | 29.5 | 29.5 | 44.8 |
| 2 | 5b1345 | 45,998 | 5.1 | 34.5 | 8 |
| 3 | d4d51a | 45,742 | 5 | 39.6 | 15.1 |
| 4 | ebba56 | 30,483 | 3.300 | 42.9 | 86.4 |
| 5 | 0ed3ea | 29,734 | 3.300 | 46.2 | 6.1 |

## 04_burst_week_by_user

Week 6 has a failure rate of about 50%. Who is behind it? The largest user against all others, week by week (conditional aggregation).

| week | jobs_largest_user | failure_pct_largest_user | jobs_other_users | failure_pct_other_users |
|---|---|---|---|---|
| 0 | 18,531 | 15 | 68,293 | 16.3 |
| 1 | 16,113 | 19.8 | 71,298 | 17.8 |
| 2 | 16,104 | 11.9 | 98,213 | 34.1 |
| 3 | 15,976 | 12.5 | 79,847 | 14.4 |
| 4 | 20,828 | 18.9 | 78,736 | 21.1 |
| 5 | 39,152 | 36.5 | 81,768 | 14.3 |
| 6 | 108,366 | 78.1 | 83,487 | 15.1 |
| 7 | 33,562 | 22.2 | 80,394 | 15.6 |

## 05_requested_gpu_and_workload

Failure rate by what the job asked for (join with the tag table), groups with at least 1,000 jobs.

| gpu_type_spec | workload | jobs | failure_rate_pct |
|---|---|---|---|
| V100M32 | none | 3,696 | 61.3 |
| V100 | none | 3,431 | 45.7 |
| none | graphlearn | 2,390 | 41.4 |
| P100 | none | 5,462 | 30.5 |
| none | none | 807,500 | 28.3 |
| none | bert | 48,653 | 10.7 |
| none | nmt | 7,916 | 7.3 |
| none | ctr | 23,768 | 5.7 |
| none | inception | 5,186 | 0.500 |

## 06_when_is_an_outcome_known

How long after submission is an outcome known? This delay is why a job must not count its own outcome, or outcomes of jobs still running, as history.

| outcome | jobs | pct_without_end_time | median_minutes_until_known | p90_hours_until_known |
|---|---|---|---|---|
| failed | 242,520 | 90.6 | 180 | 3.000 |
| succeeded | 668,148 | 0.000 | 11.1 | 3.600 |

## 07_point_in_time_feature

The model's most important kind of feature, written in SQL: the user's failure rate over the last 7 days AS IT WAS KNOWN when the job was submitted. The join condition is the whole point: an earlier job counts only if its outcome was known before this submission (e.known_at < q.start_time), not merely if it was submitted earlier. Shown for every {sample_every}th job; tests/test_sql.py checks the values against features.py.

| job_name | week | user_known_7d | user_fail_rate_7d | leaky_fail_rate_7d | failed |
|---|---|---|---|---|---|
| f8fec52e4f5f00ec0fd83bf0 | 0 | 600 | 0.003 | 0.003 | 0 |
| a9d809078ae89cd4ef1edc1d | 0 | 72 | 0.026 | 0.025 | 0 |
| 006718ad0ba6a1ecbaf1229c | 0 | 19 | 0.500 | 0.500 | 1 |
| 194f84a80fbbf60f1a08bd29 | 0 | 5,774 | 0.165 | 0.184 | 0 |
| 4298ca10d499aa537df9c21f | 0 | 2,425 | 0.125 | 0.122 | 0 |
| 056f15c9ad42590a8cd0f545 | 0 | 329 | 0.018 | 0.018 | 0 |
| cb993f73abe2ed20bb7552ee | 0 | 231 | 0.983 | 0.989 | 1 |
| 7e8cdd28298588e615bae12d | 0 | 885 | 0.082 | 0.082 | 0 |

(first 8 of 4,841 rows)

## 08_leak_in_numbers

What the point-in-time rule changes, in one table: how well each version of the feature separates failing from succeeding jobs (difference of the means), on the sampled jobs of query 07.

| sampled_labelled_jobs | gap_point_in_time | gap_with_leak | mean_abs_difference |
|---|---|---|---|
| 4,551 | 0.324 | 0.372 | 0.019 |
