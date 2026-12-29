-- How long after submission is an outcome known? This delay is why a job must not count its
-- own outcome, or outcomes of jobs still running, as history.
SELECT CASE failed WHEN 1 THEN 'failed' ELSE 'succeeded' END AS outcome,
       count(*) AS jobs,
       round(100.0 * count(*) FILTER (WHERE end_time IS NULL) / count(*), 1) AS pct_without_end_time,
       round(quantile_cont((known_at - start_time) / 60, 0.5), 1)  AS median_minutes_until_known,
       round(quantile_cont((known_at - start_time) / 3600, 0.9), 1) AS p90_hours_until_known
FROM jobs
WHERE week >= 0 AND failed IS NOT NULL
GROUP BY failed
ORDER BY outcome;
