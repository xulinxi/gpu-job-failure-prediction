-- Failure rate per week, with the change against the week before (window function).
WITH weekly AS (
    SELECT week, count(*) AS labelled_jobs, avg(failed) AS failure_rate
    FROM jobs
    WHERE week >= 0 AND failed IS NOT NULL
    GROUP BY week
)
SELECT week, labelled_jobs,
       round(100 * failure_rate, 1) AS failure_rate_pct,
       round(100 * (failure_rate - lag(failure_rate) OVER (ORDER BY week)), 1) AS change_in_points
FROM weekly
ORDER BY week;
