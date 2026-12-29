-- What the point-in-time rule changes, in one table: how well each version of the feature
-- separates failing from succeeding jobs (difference of the means), on the sampled jobs of query 07.
SELECT count(*) AS sampled_labelled_jobs,
       round(avg(user_fail_rate_7d) FILTER (WHERE failed = 1) - avg(user_fail_rate_7d) FILTER (WHERE failed = 0), 3)
           AS gap_point_in_time,
       round(avg(leaky_fail_rate_7d) FILTER (WHERE failed = 1) - avg(leaky_fail_rate_7d) FILTER (WHERE failed = 0), 3)
           AS gap_with_leak,
       round(avg(abs(user_fail_rate_7d - leaky_fail_rate_7d)), 3) AS mean_abs_difference
FROM point_in_time
WHERE failed IS NOT NULL;
