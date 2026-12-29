-- Week 6 has a failure rate of about 50%. Who is behind it? The largest user against all others,
-- week by week (conditional aggregation).
WITH largest AS (
    SELECT "user" FROM jobs WHERE week >= 0 AND failed IS NOT NULL
    GROUP BY "user" ORDER BY count(*) DESC LIMIT 1
)
SELECT week,
       count(*) FILTER (WHERE "user" IN (FROM largest))                    AS jobs_largest_user,
       round(100 * avg(failed) FILTER (WHERE "user" IN (FROM largest)), 1) AS failure_pct_largest_user,
       count(*) FILTER (WHERE "user" NOT IN (FROM largest))                    AS jobs_other_users,
       round(100 * avg(failed) FILTER (WHERE "user" NOT IN (FROM largest)), 1) AS failure_pct_other_users
FROM jobs
WHERE week >= 0 AND failed IS NOT NULL
GROUP BY week
ORDER BY week;
