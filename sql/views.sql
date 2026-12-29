-- Views over the three raw trace tables. {data_dir} is filled in by sql/run.py.
-- They repeat in SQL what features.py does in pandas for the job table, so the two can be
-- checked against each other (tests/test_sql.py).

CREATE OR REPLACE VIEW raw_jobs AS
SELECT *, row_number() OVER () AS file_row
FROM read_csv('{data_dir}/pai_job_table.csv', header = false, columns = {
    'job_name': 'VARCHAR', 'inst_id': 'VARCHAR', 'user': 'VARCHAR', 'status': 'VARCHAR',
    'start_time': 'DOUBLE', 'end_time': 'DOUBLE'});

CREATE OR REPLACE VIEW raw_tags AS
SELECT *, row_number() OVER () AS file_row
FROM read_csv('{data_dir}/pai_group_tag_table.csv', header = false, columns = {
    'inst_id': 'VARCHAR', 'user': 'VARCHAR', 'gpu_type_spec': 'VARCHAR', 'group': 'VARCHAR',
    'workload': 'VARCHAR'});

-- One row per submitted job: jobs that never started have no submission time and are dropped,
-- a job name that occurs twice keeps its first row.
CREATE OR REPLACE TABLE jobs AS
WITH started AS (
    SELECT * FROM raw_jobs WHERE start_time IS NOT NULL
    QUALIFY row_number() OVER (PARTITION BY job_name ORDER BY file_row) = 1
),
tags AS (
    SELECT * FROM raw_tags QUALIFY row_number() OVER (PARTITION BY inst_id ORDER BY file_row) = 1
),
labelled AS (
    SELECT s.job_name, s."user", s.status, s.start_time, s.end_time,
           coalesce(t.gpu_type_spec, 'none') AS gpu_type_spec,
           coalesce(t.workload, 'none')      AS workload,
           t."group"                          AS job_group,
           -- label: only Terminated is a success; Running has no recorded outcome
           CASE s.status WHEN 'Terminated' THEN 0 WHEN 'Failed' THEN 1 END AS failed,
           CAST(floor((s.start_time - min(s.start_time) OVER ()) / 86400) AS INTEGER) AS day
    FROM started s LEFT JOIN tags t USING (inst_id)
)
SELECT *,
       CASE WHEN day >= 13 THEN (day - 13) // 7 ELSE -1 END AS week,
       -- When did the outcome become observable? At the end time; a failed job without an end
       -- time counts as known 3 hours after submission; never before the submission itself.
       CASE WHEN failed IS NULL THEN NULL
            ELSE greatest(start_time,
                          coalesce(end_time, CASE WHEN failed = 1 THEN start_time + 3 * 3600 END))
       END AS known_at
FROM labelled;
