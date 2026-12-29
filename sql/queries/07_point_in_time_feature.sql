-- The model's most important kind of feature, written in SQL: the user's failure rate over the
-- last 7 days AS IT WAS KNOWN when the job was submitted. The join condition is the whole point:
-- an earlier job counts only if its outcome was known before this submission
-- (e.known_at < q.start_time), not merely if it was submitted earlier.
-- Shown for every {sample_every}th job; tests/test_sql.py checks the values against features.py.
WITH queries AS (
    SELECT * FROM (SELECT *, row_number() OVER (ORDER BY start_time, job_name) AS n FROM jobs WHERE week >= 0)
    WHERE n % {sample_every} = 0
)
SELECT q.job_name, q.week,
       count(e.job_name)                                  AS user_known_7d,
       (coalesce(sum(e.failed), 0) + 5 * 0.20) / (count(e.job_name) + 5) AS user_fail_rate_7d,
       -- the same without the point-in-time rule, for comparison: every earlier job of the user,
       -- with its final outcome, known or not. This is the leak.
       (SELECT (coalesce(sum(l.failed), 0) + 5 * 0.20) / (count(l.failed) + 5) FROM jobs l
        WHERE l."user" = q."user" AND l.start_time < q.start_time
          AND l.start_time > q.start_time - 7 * 86400)   AS leaky_fail_rate_7d,
       q.failed
FROM queries q
LEFT JOIN jobs e
       ON e."user" = q."user"
      AND e.known_at < q.start_time
      AND e.known_at > q.start_time - 7 * 86400
GROUP BY q.job_name, q.week, q."user", q.start_time, q.failed
ORDER BY q.start_time, q.job_name;
