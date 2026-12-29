-- How many jobs are there, and how many can be used? (modelling period = weeks 0 to 7)
SELECT count(*)                                              AS jobs_in_modelling_period,
       count(*) FILTER (WHERE failed IS NULL)                AS without_final_status,
       round(100.0 * count(*) FILTER (WHERE failed IS NULL) / count(*), 1) AS pct_without_final_status,
       count(DISTINCT "user")                                AS users
FROM jobs
WHERE week >= 0;
