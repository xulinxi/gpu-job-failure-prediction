-- Failure rate by what the job asked for (join with the tag table), groups with at least 1,000 jobs.
SELECT gpu_type_spec, workload, count(*) AS jobs, round(100 * avg(failed), 1) AS failure_rate_pct
FROM jobs
WHERE week >= 0 AND failed IS NOT NULL
GROUP BY gpu_type_spec, workload
HAVING count(*) >= 1000
ORDER BY failure_rate_pct DESC
LIMIT 12;
