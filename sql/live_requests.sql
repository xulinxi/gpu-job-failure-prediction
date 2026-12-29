-- What the live service was asked and what it answered, per day (table `requests`, one row per
-- logged prediction; no user or job identifiers are logged).
SELECT CAST(CAST("time" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS DATE) AS day,
       count(*)                                         AS predictions,
       count(*) FILTER (WHERE flagged)                  AS flagged,
       round(100.0 * count(*) FILTER (WHERE flagged) / count(*), 1) AS flagged_pct,
       round(avg(failure_probability), 3)               AS mean_probability,
       round(quantile_cont(failure_probability, 0.5), 3) AS median_probability,
       count(*) FILTER (WHERE user_history LIKE 'default%') AS unknown_user,
       count(DISTINCT round(failure_probability, 6))    AS distinct_answers
FROM requests
GROUP BY day
ORDER BY day;
