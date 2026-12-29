-- How concentrated is the trace? Share of the jobs per user, largest first, with a running total.
WITH per_user AS (
    SELECT "user", count(*) AS jobs, avg(failed) AS failure_rate
    FROM jobs
    WHERE week >= 0 AND failed IS NOT NULL
    GROUP BY "user"
)
SELECT row_number() OVER (ORDER BY jobs DESC, "user") AS rank,
       left("user", 6) AS user_prefix, jobs,
       round(100.0 * jobs / sum(jobs) OVER (), 1) AS pct_of_jobs,
       round(100.0 * sum(jobs) OVER (ORDER BY jobs DESC, "user") / sum(jobs) OVER (), 1) AS cumulative_pct,
       round(100 * failure_rate, 1) AS failure_rate_pct
FROM per_user
ORDER BY rank
LIMIT 5;
