# ComputeGuard Predict: will this GPU job fail?

[![CI](https://github.com/xulinxi/gpu-job-failure-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/xulinxi/gpu-job-failure-prediction/actions/workflows/ci.yml)
[![Retrain and monitor](https://github.com/xulinxi/gpu-job-failure-prediction/actions/workflows/retrain.yml/badge.svg)](https://github.com/xulinxi/gpu-job-failure-prediction/actions/workflows/retrain.yml)

Capstone 1 project for [ML Zoomcamp 2026](https://datatalks.club/courses/ml-zoomcamp) (DataTalks.Club).

A machine-learning service that looks at a job **at the moment it is submitted** to a shared GPU
cluster and predicts the probability that it will end in failure, so the platform can react
before GPU time is wasted.

| | |
|---|---|
| Data | [Alibaba PAI GPU cluster trace 2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020): about 1 million jobs, 69 days, CC BY 4.0 |
| Task | Binary classification: will the job end with status `Failed`? |
| Final model | Logistic regression on 27 features, chosen with time-based cross-validation |
| Result on unseen weeks | ROC AUC 0.854 on a normal week (95% interval 0.82 to 0.91 when users are resampled), against 0.759 for a single-feature rule (ranking jobs by the job group's recent failure rate). On both test weeks together it is 0.943, which is flattering: one of them contains a burst of failures that is easy to spot |
| Service | FastAPI and Docker; deployed on AWS Lambda (container image behind a Function URL): [page for people](https://teqhdu7f43xavswpiicv27qjw40zuayx.lambda-url.us-east-1.on.aws/ui), [live docs](https://teqhdu7f43xavswpiicv27qjw40zuayx.lambda-url.us-east-1.on.aws/docs) |

![Architecture](images/architecture.png)

*Panel 3 shows the deployment on AWS Lambda. The scripts are in [`deploy/`](deploy); the live URL and
a test call are in [section 9](#9-cloud-deployment-on-aws-lambda).*

## Contents

1. [Problem description](#1-problem-description)
2. [Data](#2-data)
3. [What the analysis found](#3-what-the-analysis-found)
4. [Repository layout](#4-repository-layout)
5. [Setup: dependencies and virtual environment](#5-setup-dependencies-and-virtual-environment)
6. [Reproduce: data, notebook, training](#6-reproduce-data-notebook-training)
7. [Run the prediction service](#7-run-the-prediction-service)
8. [Docker](#8-docker)
9. [Cloud deployment on AWS Lambda](#9-cloud-deployment-on-aws-lambda)
10. [Tests](#10-tests)
11. [Limitations and next steps](#11-limitations-and-next-steps)
12. [Where to find each evaluation criterion](#12-where-to-find-each-evaluation-criterion)
13. [Licenses and acknowledgements](#13-licenses-and-acknowledgements)

## 1. Problem description

**The situation.** Companies that train machine-learning models share a pool of GPUs between many
teams. GPUs are expensive and there are never enough of them, so jobs wait in a queue. In the
trace used here, **one job in four ends in failure**. A failed job has still occupied GPUs, its
owner has waited for nothing, and everybody behind it in the queue has waited longer.

**The idea.** These failures are not random. Jobs fail in streaks, most likely because a job with
a mistake is submitted again and again until somebody fixes it. If the platform can estimate the
risk of a job when it is submitted, it can act while acting is still cheap:

* run a short pre-flight check before handing over the GPUs,
* warn the user ("the last 8 runs of this job failed"),
* keep a risky job away from the scarcest GPU models (a costlier reaction, which would need a
  higher threshold than the one derived below for the cheap check).

**What this project builds.**

* A model that returns the failure probability of a job from information that exists at
  submission time: what the job asks for (tasks, CPU, memory, GPUs) and how earlier jobs of the
  same user and the same job group ended.
* A decision rule on top of it. A missed failure is assumed to cost as much as 5 false alarms,
  which leads to a threshold of 0.16 on the probability.
* A web service (`POST /predict`) that a scheduler could call for every submission, packaged
  with Docker, with scripts that deploy it to AWS Lambda.

**What it is not.** The trace does not record *why* a job failed, so this is not a root-cause
tool and not a hardware-failure predictor. Many failures in such clusters come from the job
itself (bugs, wrong paths, bad configuration). The model predicts *that* a job is likely to
fail, not the reason.

**The hard part: no peeking.** The interesting engineering problem in this project is to make
sure the model only uses what is really known at submission time. Section 3 lists five traps in
this dataset: four ways in which it gives the answer away if you are not careful, and one
pattern that only looks like signal.

## 2. Data

**Source.** The [Alibaba cluster trace GPU v2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)
was collected on a production cluster of Alibaba's Platform for AI (PAI) with more than 6,500
GPUs on about 1,800 machines, in July and August 2020. Three of its seven tables are used:

| Table | One row per | Used for |
|---|---|---|
| `pai_job_table` | job | user, submission time, final status (the label) |
| `pai_task_table` | task of a job | requested CPU, memory, GPUs, number of instances, task role |
| `pai_group_tag_table` | job | job group (repeats of the same job), requested GPU model, workload tag |

The other four tables are deliberately not used. Three of them describe what happened *after*
submission (instance launches, sensor metrics, machine metrics). The fourth lists the hardware of
each machine; a job can only be joined to it through the machine it was placed on, which is not
known at submission time.

**Size.** 1,055,501 jobs from 1,433 users; the submission times span 69 days. The trace only
fills up on day 6, and the history features look back 7 days, so days 0 to 12 are used as history
only: they feed the history features of later jobs. The modelling period is day 13 to day 68
(8 weeks). After cleaning, 910,172 jobs of that period with a known outcome are used for
modelling; 26.6% of them failed.

![Jobs and failure rate per day](images/failure_rate_per_day.png)

The failure rate is far from stable. In most weeks it is between 14% and 22%, but there are
spikes, and the largest one (days 59 and 60, where three jobs in four fail) disappears when the
largest user is left out. This is why every model in this project is validated on later weeks
than it was trained on.

**Getting the data.** The files are not stored in this repository (360 MB). After the setup in
section 5, `uv run python download_data.py` downloads them (about 150 MB compressed), verifies
the SHA-256 checksums published by the trace authors and unpacks them into `data/raw/` (see
section 6).

**Jobs the model was never evaluated on.** 57,591 of the 968,259 jobs in the modelling period
(5.9%; between 3.6% and 8.0% per week) never reached a final status in the trace (still
`Running` when it ends, or cut off), so they have no label and are left out of training and
evaluation, as are 496 finished jobs whose request was not fully recorded (all of them failed).
A live service would score such jobs too: nothing here says how well.

No account is needed. If the official download server cannot be reached or delivers an incomplete
file, the script falls back to a mirror kept by one of the trace authors. `train.py` and the
notebook call the same code, so they also fetch the data by themselves when it is missing.

## 3. What the analysis found

Everything in this section is worked out step by step in [`notebook.ipynb`](notebook.ipynb).

### Five traps in this dataset (four of them leakage)

| Trap | Why it is a problem | What was done |
|---|---|---|
| `end_time` and job duration | 90% of the failed jobs have no end time. The rule "end time is missing" alone has AUC 0.95. | Never used as a feature. |
| GPU model in the task table | It is the model the scheduler *assigned* after submission. Only 1.6% of the jobs requested one. | Only the *requested* GPU model is used. |
| Missing CPU / memory request | It only occurs in tasks that never completed (task status `Running` or `Waiting`), and all 543 finished jobs that contain such a task failed. | Not a feature; these jobs are excluded from training and evaluation. |
| Hour of day and weekday (not leakage, but misleading) | They look predictive, but the pattern is mostly the signature of one user who submits 29.5% of the jobs used for modelling. | Not model features. An ablation confirms they add nothing. |
| History of earlier jobs | A job's outcome is not known the moment it is submitted. Counting it too early leaks the future. | An outcome only counts once it was observable: at the end time, or 3 hours after submission for failures without one. |

### Features

27 features in two families, all computed by [`features.py`](features.py):

* **Request (13):** number of tasks and instances; total and per-instance CPU, memory and GPUs;
  whether the job uses a GPU or a fraction of one; the task-role signature (for example
  `ps+worker`); the requested GPU model; the workload tag.
* **History (14):** for the user and for the job group, computed *as of the submission time*:
  how many jobs were submitted recently, how many outcomes are known, the smoothed failure rate,
  whether the last known outcome was a failure, and how long ago that was.

### Validation: always predict the future

The modelling period (days 13 to 68) is cut into 8 weeks, numbered 0 to 7.

```
week        0    1    2    3    4    5  |   6      7
fold 1      train---->  val             |
fold 2      train--------->  val        |   final test
fold 3      train-------------->  val   |   (not used for tuning
fold 4      train------------------> val|    or model choice)
```

Tuning, the choice of the model and the decision threshold use weeks 0 to 5 only. (The notebook
was run end to end several times during development, so the test scores were visible before the
final version existed.) The exploratory charts do cover all eight weeks (that is how the burst
in week 6 is visible at all). The two feature decisions taken from them (describing users by
their recent behaviour instead of their id, and leaving out hour and weekday) only remove
inputs, and the second was checked again in cross-validation. Fold boundaries are not embargoed:
labels of jobs submitted in the last hours before a boundary are used although they arrive
slightly later.

A random split would have been misleading here: with a random split XGBoost scores 0.945, on the
following week only 0.881.

### Models

Mean ROC AUC over the four validation weeks, and on the test weeks after retraining on weeks 0 to 5:

| Model | Tuned | CV AUC | Test AUC, all | Test AUC, normal week 7 | Test AUC, without the largest user |
|---|---|---|---|---|---|
| **Logistic regression (final)** | `C` | **0.912** | **0.943** | 0.854 | 0.890 |
| XGBoost | `eta`, trees, `max_depth`, `min_child_weight` | 0.909 | 0.917 | 0.846 | 0.900 |
| Random forest | trees, `max_depth`, `min_samples_leaf` | 0.908 | 0.923 | 0.848 | 0.895 |
| Decision tree | `max_depth`, `min_samples_leaf` | 0.877 | 0.903 | 0.824 | 0.882 |
| Rule: rank by the job group's recent failure rate | | 0.823 | 0.866 | 0.759 | 0.778 |

The cross-validation figures come from the notebook's tuning runs, which fit on at most 150,000
sampled training rows per fold. `train.py` repeats the cross-validation of the final model on all
rows and gets 0.9126 (`model/metrics.json`).

![Cross-validated AUC per validation week](images/cv_auc_per_week.png)

How to read it:

* Logistic regression, XGBoost and random forest are practically tied (the single decision tree
  is clearly behind), and all four trained models beat the single-feature rule by a wide margin.
  The simplest one was chosen: it has the best cross-validation score and needs no extra library
  in the service. On the test weeks it also turned out to have the lowest Brier score of the four
  (0.089 against 0.106 to 0.125). That 0.089 includes the burst week; on the normal week it is
  0.109, against 0.144 for always predicting that week's failure rate.
* The tie is not a verdict on XGBoost: its grid did not go below 100 trees, although on the one
  fold where the notebook draws learning curves they peak earlier, so 0.909 may understate it
  slightly.
* The headline 0.943 is flattering. Test week 6 contains a burst of failing jobs from the largest
  user, which is easy to detect. The fair numbers are the normal week (0.854) and the jobs
  without the largest user (0.890).
* Nearly all of the signal is in the **history**, not in the request: a model that only sees
  what the job asks for reaches 0.55 in cross-validation.
* **The model mostly tells risky users and job groups from calm ones.** Inside one user it ranks
  much less well: on the normal test week the AUC computed separately within each user (217
  users with at least 30 jobs and both outcomes) is 0.66 on average and 0.71 weighted by jobs,
  against 0.854 overall. "Is this submission riskier than this user's usual one?" is a harder
  question than the overall number suggests.

**How to read a probability: as a ranking, not literally at the top.** Fixed bins on the normal
test week ([`monitoring/diagnostics_report.md`](monitoring/diagnostics_report.md)):

| Predicted | Jobs | Observed failure rate |
|---|---|---|
| below 0.1 | 64,803 | 0.04 |
| 0.1 to 0.3 | 27,816 | 0.18 to 0.30 (predicted 0.14 to 0.24: slightly too low) |
| 0.3 to 0.7 | 11,740 | 0.38 to 0.54 |
| 0.7 to 0.9 | 4,453 | 0.52 |
| 0.9 and above | 5,075 | 0.76 |

Up to about 0.6 the numbers can be taken roughly as stated. Above 0.7 the model is overconfident:
those 9,528 jobs have a mean prediction of 0.88 and 65% of them fail. So on an ordinary week a
"high" answer means "about half to three quarters of such jobs fail", not "nearly certain".
Ordinary recalibration does not repair it: isotonic regression fitted on the validation weeks
still gives these jobs 0.84 on average, and the Brier score only moves from 0.1091 to 0.1072.
The cause is drift, not a fixed bias: 57% of these jobs belong to the largest user, and that
week 56% of that user's high-score jobs failed, against 76% for everyone else's. The notebook's
calibration plot uses bins with equal numbers of jobs, which averages this top end away. The
decision threshold (0.16) sits in the well-calibrated range, so flagging is not affected; a
rolling recalibration on the last week or two is the planned fix (section 11).

### From probability to decision

With a missed failure costing 5 false alarms, the cost-minimising threshold on the validation
weeks is 0.16. On the normal test week the service then flags 30% of the jobs and catches 76% of
the failures; 45% of the flagged jobs really fail (base rate 17.5%). The expected cost is less
than half of flagging nothing or flagging everything.

## 4. Repository layout

```
├── README.md
├── LICENSE                 MIT for the code; the data keeps CC BY 4.0 (section 13)
├── notebook.ipynb          data preparation, leakage audit, EDA, feature importance,
│                           model comparison and tuning, final evaluation, threshold
├── features.py             feature engineering, shared by notebook, training and service
├── download_data.py        downloads and verifies the trace
├── train.py                trains the final model and saves it
├── predict.py              FastAPI web service
├── explain.py              splits one prediction into a contribution per feature
├── request_log.py          optional log of the predictions the live service made (DynamoDB)
├── web/index.html          page for people: check a job, see what drives the risk, dashboard
├── monitoring/
│   ├── drift.py            drift report: weekly PSI of inputs and scores, failure rate, quality
│   ├── drift_report.md     its output for the eight weeks of the trace (also as .json)
│   ├── release_gate.py     decides blocked / same / release for a newly trained model
│   ├── paired_gate.py      both models on the same jobs: is the candidate worse beyond chance?
│   ├── paired.py           intervals from resampling users, paired differences
│   ├── diagnostics.py      calibration in fixed bins, ranking inside a user, coverage
│   ├── diagnostics_report.md   its output (also as .json)
│   ├── ab_test.py          simulated A/B test of model against rule, with A/A check (+ report)
│   ├── label_free.py       AUC estimated without outcomes, checked on past weeks (+ report)
│   ├── live_metrics.py     requests, errors and answer time of the live service as a table
│   ├── replay.py           replays the trace week by week and compares update policies
│   └── replay_report.md    its output (also as .json)
├── experiments/
│   └── track_mlflow.py     logs the validation runs and the committed model to a local MLflow store
├── model/
│   ├── model.bin           trained pipeline + threshold + history snapshot (written by train.py)
│   └── metrics.json        cross-validation and test metrics of the saved model
├── sql/                    the trace analysed in SQL with DuckDB: views.sql, queries/, run.py,
│                           report.md; live_requests.py/.sql for the live request log
├── tests/                  unit tests (features, point-in-time logic, API, explanation and
│                           page, request log, threshold, download)
├── .github/workflows/      ci.yml: tests, Docker build and smoke test on pushes to main and on
│                           pull requests; retrain.yml: weekly retraining, release gate,
│                           drift check and gated automatic deployment
├── Dockerfile
├── .dockerignore           only the files the image needs are sent to the build
├── deploy/                 AWS Lambda deployment, smoke test and teardown scripts; release.sh
│                           promotes a retrained model if it passes the gate and the tests;
│                           update.sh rolls out a new image and rolls back if the live
│                           answers are wrong; github_deploy_role.sh lets GitHub Actions do it
├── images/                 figures used in this README
├── pyproject.toml          dependencies
├── uv.lock                 exact locked versions
├── .python-version         Python version used by uv (3.12)
├── .gitattributes          keeps LF line endings in the shell scripts
└── .gitignore
```

## 5. Setup: dependencies and virtual environment

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12. uv is a package and
environment manager that does the job of pip + virtualenv (or Pipenv): it creates the virtual
environment and installs exactly the versions recorded in a lock file. Dependencies are declared
in `pyproject.toml` and pinned in `uv.lock`.

```bash
# 1. install uv, if you do not have it yet
curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux; then open a new terminal
# Windows (PowerShell): powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# alternatives: pipx install uv, brew install uv, or pip install uv inside a virtual environment

# 2. get the code
git clone https://github.com/xulinxi/gpu-job-failure-prediction.git
cd gpu-job-failure-prediction

# 3. create the virtual environment in .venv and install the locked versions
uv sync
```

`uv sync` downloads Python 3.12 if needed, creates the virtual environment `.venv/` inside the
project and installs everything, including the notebook and test tools. Then either prefix
commands with `uv run` (as in this README) or activate the environment:

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

The web service and `train.py` need fewer packages (`uv sync --no-dev`); that is what the Docker
image installs. On an Intel Mac two packages that only the notebook tools use
(`argon2-cffi-bindings`, `turbohtml`) have no prebuilt wheel in the lock file, so `uv sync` has to
build them from source. If that fails there, run `uv sync --no-dev` and add `--no-dev` to the
`uv run` commands for `download_data.py`, `train.py` and `uvicorn` (for example
`uv run --no-dev python train.py`): a plain `uv run` installs the notebook and test tools again.
The notebook and the tests need those tools; the Docker image does not.

## 6. Reproduce: data, notebook, training

```bash
uv run python download_data.py        # about 150 MB download, a few minutes
uv run python train.py                # about 20 seconds
```

`train.py` builds the features from the raw tables, repeats the time-based cross-validation for
the final model, derives the decision threshold, trains on weeks 0 to 5, evaluates on weeks 6 and
7 and writes `model/model.bin`, `model/metrics.json` and the example requests used by the API
tests. Expected output (shortened):

```
2/5 expanding-window cross-validation (weeks 2-5) and decision threshold ...
    mean AUC 0.9126 | threshold 0.16 (missed failure = 5 false alarms)
3/5 training on weeks 0-5, evaluating on the hold-out weeks 6-7 ...
    all_test_jobs          AUC 0.9430  AP 0.9242  precision 0.730  recall 0.914  flagged 47.9%
    week_7_normal          AUC 0.8541  AP 0.5898  precision 0.448  recall 0.760  flagged 29.6%
```

The trained model is also committed, so the service and the tests work without retraining.

To re-run the notebook (6 to 8 minutes on a recent laptop):

```bash
uv run jupyter lab notebook.ipynb
# or without opening it:
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

## 7. Run the prediction service

The service ([`predict.py`](predict.py)) is written with [FastAPI](https://fastapi.tiangolo.com/),
a web framework in the same role as Flask that also validates the input and generates
interactive documentation. Start it with:

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
```

Interactive documentation with ready-made examples: <http://localhost:9696/docs>

A page for people, with a form, the explanation of each answer and a model dashboard:
<http://localhost:9696/ui> (described [below](#a-page-for-people-and-an-explanation-of-each-answer)).

In a second terminal:

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
        "user": "team-a",
        "group": "nightly-training",
        "tasks": [
          {"role": "ps",     "instances": 2, "cpu_cores": 6, "memory_gb": 19.5, "gpus": 0},
          {"role": "worker", "instances": 8, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 1}
        ],
        "history": {
          "user_sub_1h": 3, "user_sub_1d": 12, "user_sub_7d": 40,
          "user_known_1d": 9, "user_fail_rate_1d": 0.7,
          "user_known_7d": 35, "user_fail_rate_7d": 0.45,
          "user_last_failed": 1, "user_hours_since_known": 0.2,
          "group_sub_7d": 10, "group_known_7d": 8, "group_fail_rate_7d": 0.8,
          "group_last_failed": 1, "group_hours_since_known": 0.2
        }
      }'
```

This is a job group whose recent runs mostly failed. The answer:

```json
{
  "failure_probability": 0.984116,
  "flagged": true,
  "risk_level": "high",
  "threshold": 0.16,
  "history_source": {"user": "request", "group": "request"},
  "unknown_inputs": []
}
```

On Windows run the `curl` commands and `./deploy/smoke_test.sh` in Git Bash or WSL, or use
<http://localhost:9696/docs>: open `POST /predict`, press *Try it out*, choose an example and
press *Execute*.

Without the `history` object the same job is scored as coming from an unknown user and group
(probability 0.44, `"risk_level": "elevated"`). The three examples in `/docs` and in
`deploy/smoke_test.sh` cover a new user, a failing job group and a healthy one.

**Request**

| Field | Meaning |
|---|---|
| `tasks` | Required. One entry per task role: `role` (for example `worker`, `ps`, `PyTorchWorker`; upper or lower case), `instances` (optional, default 1) and, **per instance**, `cpu_cores`, `memory_gb` and `gpus` (optional, default 0; `0.5` means half a GPU). The service joins the roles of a job into one input of the model (`ps` and `worker` become `ps+worker`), so each role is listed once (its copies go into `instances`) and a role name cannot contain `+`. A role or a combination the model has never seen is still scored and is reported as `roles` in `unknown_inputs`. |
| `user`, `group` | Optional identifiers. `group` is the id shared by repeats of the same job. |
| `gpu_type_spec`, `workload` | Optional: requested GPU model (`P100`, `T4`, `V100`, `V100M32`) and workload tag (`bert`, `ctr`, `graphlearn`, `inception`, `nmt`, `resnet`, `rl`, `vgg`, `xlnet`), in upper or lower case. A value the model has never seen is still scored, the way the training pipeline scores unseen values, and is reported in `unknown_inputs` (as `gpu_type_spec` or `workload`). |
| `history` | Optional: your own values for the 14 history features (see `features.py`). Send all nine `user_*` and / or all five `group_*` features for a user or group you track; anything left out falls back to the snapshot or the defaults. `*_hours_since_known` of 168 or more means that no outcome became known in the last 7 days: `*_last_failed` is then ignored, as in training. For a user or group that is not in the snapshot the default of `*_hours_since_known` is 168, so `*_last_failed` has no effect there unless a smaller `*_hours_since_known` is sent with it. |

**Response**

| Field | Meaning |
|---|---|
| `failure_probability` | Estimated probability that the job ends with status `Failed`. |
| `threshold` | The decision threshold stored with the model (0.16). |
| `flagged` | `true` if the probability is at or above the threshold. |
| `risk_level` | `low` below the threshold, `elevated` from the threshold up to 0.5, `high` from 0.5. |
| `history_source` | Where the history came from, for the user and for the group (see below). |
| `unknown_inputs` | Which of `roles`, `gpu_type_spec`, `workload` had a value the model has never seen; empty if none. |

**Where the history comes from.** The model needs to know how the user's and the group's recent
jobs ended. The service looks for it in this order:

1. the `history` object of the request, for a platform that keeps these counters itself;
2. a snapshot shipped with the model: the history of the 740 users and 45,729 job groups that
   were active in the last week of the trace (so ids from the trace work out of the box);
3. neutral defaults for a user or group nobody has seen before.

`history_source` in the response says which one was used, separately for the user and for the
group: `request`, `snapshot`, `default (unknown user)` / `default (unknown group)`, or
`request + snapshot` / `request + default` when only some of the features were sent. The service
does not compute the history from raw events: a platform that sends its own counters has to
compute them the way `features.py` does.

Invalid input (no tasks, negative resources, unknown fields, numbers that are not finite, counters
that contradict each other, the same role listed twice) is rejected with HTTP 422 and a message
that names the field; the answer lists at most 20 problems.

Other endpoints: `GET /health` (liveness) and `GET /` (model information).

### A page for people and an explanation of each answer

The API is made for programs. These additions make the same model usable by a person; they do
not change `/predict`.

* **`GET /ui`** is a single self-contained page ([`web/index.html`](web/index.html), no external
  scripts or fonts). *Check a job*: pick one of the three examples or fill in a job, and the page
  shows the probability, the risk level, the threshold and what drives the estimate. *Model
  dashboard*: the validation AUC per week, the held-out test weeks and the cost of the chosen
  threshold against flagging everything or nothing.

  ![The page: one job checked, with what drives the estimate](images/ui_check_a_job.png)

  ![The dashboard tab, with the recent requests of the live service](images/ui_dashboard.png)

* **`POST /explain`** takes the same request as `/predict` and returns the same prediction plus
  one contribution per model feature (27), in log-odds, largest first.
* **`GET /recent-requests`** returns the newest predictions of the running service, if it keeps a
  request log (section 10); the dashboard tab shows them. Without a log it answers
  `{"enabled": false}` and the page hides the panel.
* **`GET /model-info`** returns the cross-validation and test metrics that `train.py` stored
  with the model; the dashboard reads them from there.

```bash
curl -X POST http://localhost:9696/explain -H "Content-Type: application/json" \
  -d '{"user": "a-new-user", "tasks": [{"role": "worker", "instances": 1, "cpu_cores": 6, "memory_gb": 29.3, "gpus": 0.5}]}'
```

How to read the explanation ([`explain.py`](explain.py)): the model is a logistic regression,
so its log-odds are a plain sum, `base + one contribution per feature`, and the split is exact
(a test checks that it reproduces scikit-learn's own number). For a numeric feature the
contribution is the coefficient times the standardised value, which is 0 for a job that is
average on the training weeks; this is what SHAP's linear explainer gives when the features are
treated as independent, so the `shap` package is not needed. For the three categorical features
the reference point is "no category" rather than "average job", so those numbers are a split of
the sum, not SHAP values. Two cautions: counters that move together (jobs submitted and jobs
with a known outcome) often get large opposite contributions that cancel, which is why the page
shows the sums for the request, the user's history and the group's history first; and a
contribution says what the model leans on, not what causes a failure.

## 8. Docker

If the service from section 7 is still running, stop it first (Ctrl+C): both use port 9696.

```bash
docker build -t computeguard-predict .
docker run --rm -p 9696:9696 computeguard-predict
```

In a second terminal:

```bash
./deploy/smoke_test.sh http://localhost:9696      # health check + three example predictions
```

The smoke test fails unless every call returns HTTP 200, every prediction contains a probability,
and the failing and the healthy example are flagged / not flagged.

The image is based on `python:3.12-slim-bookworm`, installs the locked runtime dependencies with
uv, copies `features.py`, `explain.py`, `predict.py`, `web/index.html` and `model/model.bin`, and runs as a non-root user. The
same Dockerfile is used for the cloud deployment.

## 9. Cloud deployment on AWS Lambda

The service runs as a container image on **AWS Lambda** behind a public **Function
URL**. Lambda was chosen because the service is stateless and, as a course demo, is called
only now and then: there is no server to keep running and it costs practically nothing while
idle. The trace's own volume (about 1 million submissions in 69 days; up to 7,466 from a single
user within one hour, with shorter bursts above that rate) would not be a problem for Lambda
itself, but two things would have to change for a real scheduler: the limit of 5 parallel
requests that `deploy.sh` sets as a cost guard (`MAX_CONCURRENCY`), and the cold start, for which
a scheduler that cannot wait would need provisioned concurrency or an always-on container
service.
The [AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter) inside the image
translates Lambda invocations into ordinary HTTP requests, so the FastAPI app is the same code
that runs locally.

```
client ──HTTPS──▶ Lambda Function URL ──▶ Lambda (container image from Amazon ECR)
                                            └─ Lambda Web Adapter ─▶ uvicorn ─▶ FastAPI /predict
```

**Live service**

Deployed with `deploy/deploy.sh` on 2026-12-28 (region `us-east-1`):

* Service URL: <https://teqhdu7f43xavswpiicv27qjw40zuayx.lambda-url.us-east-1.on.aws>
* Page for people (check a job, explanation, dashboard): <https://teqhdu7f43xavswpiicv27qjw40zuayx.lambda-url.us-east-1.on.aws/ui>
* Interactive docs: <https://teqhdu7f43xavswpiicv27qjw40zuayx.lambda-url.us-east-1.on.aws/docs>

```bash
curl https://teqhdu7f43xavswpiicv27qjw40zuayx.lambda-url.us-east-1.on.aws/health
```

The image below is the output of `./deploy/smoke_test.sh` run against the live URL right after the
deployment (rendered from the terminal text). The three answers are the same six-decimal values
as locally and in the tests.

![Smoke test against the live Lambda URL](images/lambda_smoke_test.png)

Measured on this deployment, with the request log switched on: a cold start (first call after a
quiet period) answered in 5.4 and 6.6 s (two forced cold starts), of which 3.8 to 5.2 s is
Lambda's reported init time and about 1 s is the first write to the request log; the very first
call after a deployment took 20 to 26 s. A warm call takes about 0.21 s end to end and about
65 ms inside the function, with about 340 MB of memory used. Without the request log the same
numbers were 4.7 s, 0.15 s, a few milliseconds and 305 MB: writing one log entry costs about
60 ms per request, which is the price of knowing what the service answered. In this deployment the
account's Lambda quota (10 parallel executions) was too small to reserve 5 for the function, so
`deploy.sh` printed its warning and the account quota of 10 is the limit. The service will be
removed with `deploy/teardown.sh` after the peer-review period; the screenshot stays as the
record.

**Deploy it yourself** (needs Docker, AWS CLI v2 version 2.32 or newer, and AWS credentials):

```bash
aws login                    # or any other way of providing credentials
./deploy/deploy.sh           # creates or updates everything, then runs the smoke test
./deploy/teardown.sh         # deletes everything again
```

The identity you deploy with must be allowed to create ECR repositories, IAM roles, Lambda
functions and CloudWatch log groups; for `aws login` an IAM user or role also needs the AWS
managed policy `SignInLocalDevelopmentAccess`. The function and its image are built for `arm64`
by default (native on Apple Silicon, emulated by Docker Desktop elsewhere); set
`LAMBDA_ARCH=x86_64` to change that, for example on an x86-64 Linux host without QEMU emulation,
where the arm64 build stops with `exec format error`. On Windows run `deploy.sh` and
`teardown.sh` in WSL with the Linux AWS CLI: they were not tested in Git Bash, which rewrites
arguments that start with a slash, such as the name of the log group.

[`deploy/deploy.sh`](deploy/deploy.sh) creates, in the Region of your AWS CLI configuration
(`AWS_REGION` overrides it; `us-east-1` if none is set):

| Resource | Purpose |
|---|---|
| ECR repository `computeguard-predict` | private registry for the Docker image (keeps the two newest images) |
| IAM role `computeguard-predict-lambda` | execution role that may write logs and may add items to, and read them from, the one table below |
| DynamoDB table `computeguard-predict-requests` | the request log: provisioned with 2 read and 2 write units, entries expire after 30 days (`REQUEST_LOG=off ./deploy/deploy.sh` leaves it out) |
| CloudWatch log group | logs, kept for 14 days |
| Lambda function `computeguard-predict` | the container (arm64), 1024 MB memory, 30 s timeout, at most 5 parallel requests (reserved concurrency; if the account's Lambda quota is too small to reserve it, `deploy.sh` prints a warning and the account quota is the limit) |
| Function URL | public HTTPS endpoint without authentication |

The script can be run again to roll out a new image, and it stops with the AWS error message if
a step fails. Its last line is the teardown command with the Region and the name it used.
`teardown.sh` lists everything it could not delete and then ends with an error; if it finds none
of the regional resources, it says that they may exist in another Region.
Cost: Lambda's free tier covers 1 million requests per month; storing the image costs a few cents
per month. The table uses provisioned capacity on purpose, because DynamoDB's always-free
allowance (25 read and 25 write units per Region) covers provisioned capacity and not on-demand
requests.

## 10. Tests

```bash
uv run pytest
```

| File | What it checks |
|---|---|
| `tests/test_features.py` | Request features and units; the job table (labels, the time an outcome becomes known, jobs without a group) and the split into weeks; **point-in-time correctness** of the history features: a job never sees its own outcome or the future (also when jobs share a second, or when a record ends before it starts), a failure only becomes visible after the delay, events exactly on a window edge are outside, windows expire. The fast implementation is compared with a slow literal one on a random trace. The snapshot equals the point-in-time computation and keeps only recently active users and real groups; leaky columns are not features. |
| `tests/test_api.py` | Health check; the three documented examples return the documented answers, and `/openapi.json` carries them; validation errors, including NaN, Infinity and broken Unicode, and the size of the 422 answer; one task per role; spelling and unseen values of the categorical inputs; the `history_source` labels; direction of the predictions; and **request features and model**: for 30 real jobs from the test weeks, sent together with their offline history values, the API must return the probability that was computed offline (difference of at most 0.000002). |
| `tests/test_train.py` | The cost function and the choice of the threshold on a toy example with exact values; cross-validation is an expanding window: it trains on all weeks before the validation week, never on the test weeks, and keeps rows, labels and predictions together. The final fit and the hold-out evaluation in `train.py` are not unit-tested: they are checked by running `train.py` (section 6). |
| `tests/test_explain.py` | The explanation is exact: the intercept plus the 27 contributions reproduces the log-odds scikit-learn predicts, and `/explain` returns the same prediction as `/predict`; every model feature appears once; a numeric feature at its training mean contributes 0; a value the model never saw is scored as the encoder's "infrequent" category; `/explain` rejects what `/predict` rejects; `/model-info` equals `model/metrics.json`; the page is self-contained (no external hosts), writes answers as text, and its history fields and defaults match the service. |
| `tests/test_monitoring.py` | The drift measures on made-up samples with known answers: PSI against a hand calculation, empty bins, a feature that is mostly zero, values outside the reference range, new categories, and a weekly report that flags the one week that differs; the committed drift report repeats the saved test metrics. A scheduled drift check that fails only on a score alert of the checked week. The quality gate described below. The release gate: a model equal to the deployed one passes, a loss within the tolerance passes and a larger loss is blocked on every measure, a better model always passes, and models evaluated differently or with missing numbers are blocked. |
| `tests/test_sql.py` | The job table built in SQL equals the one built by `features.py` on a made-up trace (same jobs, labels, weeks, time the outcome became known); the point-in-time feature in SQL equals the pandas feature for every job, and differs from the leaky version; every query runs; on the real trace the published counts come out. |
| `tests/test_ab_and_monitoring.py` | On made-up users with a known answer: the checked share is exactly the budget; an A/A test has no true difference and few false alarms; the better score wins and the estimate is unbiased; the shadow comparison is at least twice as precise; one very large user inflates the noise and breaks the intervals. The label-free AUC equals the real one for calibrated probabilities and is fooled when outcomes stop following the scores. The monitoring script watches what the caller sees, never alarms on missing data, and teardown removes everything it creates. |
| `tests/test_diagnostics.py` | Resampling takes whole users and is reproducible; the interval is wider than when jobs are treated as independent; the paired comparison says worse, better or no relevant difference on made-up models, and a tiny but consistent difference does not block because of the margin; the release gate follows the paired result; calibration bins; AUC inside a user; the committed diagnostics belong to the committed model. |
| `tests/test_request_log.py` | The request log against a fake table: nothing is logged without a table; the answers are byte for byte the same with and without the log; an entry holds the outcome and coarse facts but never the user or group id; rejected requests are not logged; `/recent-requests` is newest first, summarised and bounded; a broken table never breaks a prediction. |
| `tests/test_download.py` | Checksum verification of the archive and of the table inside it, extraction into the data folder only, and the fall-back to the mirror when the official download fails or is incomplete (the real download function runs against a fake network). Nothing is downloaded. |

The tests need neither the raw data nor a retraining run: they use the committed model and example
requests. A GitHub Actions workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs
them on every push to `main` and on every pull request, and then builds the Docker image and
calls the running container.

### Beyond the course requirements: quality gate, drift report, experiment tracking, retraining loop, replay

Additions that a service like this needs once it is retrained and watched over time. None of
them changes the model or the API.

**Quality gate (model regression test).** [`tests/test_monitoring.py`](tests/test_monitoring.py)
reads `model/metrics.json` and fails if a retrained model is clearly worse than the committed
one: mean cross-validated AUC below 0.90, AUC on the normal test week below 0.84 or without the
largest user below 0.875, Brier score on the normal week above 0.12, or a threshold that no
longer beats "flag everything" and "flag nothing" on every test slice. It also checks that
`metrics.json` and `model.bin` describe the same model. It needs no data, so it runs in CI
with the other tests.

**Drift report.** [`monitoring/drift.py`](monitoring/drift.py) replays the eight weeks as if they
arrived one after another and compares each with the training weeks: the population stability
index (PSI) of every feature and of the predicted probabilities, the failure rate, and the
quality at the threshold. Its output is committed as
[`monitoring/drift_report.md`](monitoring/drift_report.md).

```bash
uv run python monitoring/drift.py        # needs the raw trace, about 15 seconds
```

On this trace it flags exactly the week the analysis already singled out: in week 6, the burst
of failures by one user, the score PSI is 0.72 (alert) and 16 of the 27 features are on alert,
while the normal week 7 stays stable at 0.04. Two honest limits: the PSI levels (0.1 and 0.25)
are a convention, and this is a report on recorded weeks, not a monitor wired to the live
service. The live service keeps its own, separate record (next paragraph).

**Request log of the live service.** [`request_log.py`](request_log.py) writes one entry per
prediction to a DynamoDB table, and the dashboard tab of the page shows the newest ones
(`GET /recent-requests`): time, probability, risk level, the size of the job and where the
history came from. The rules it follows: it stores **no user or group ids** and no network
addresses, because the URL is public; entries expire after 30 days; it can never fail or change
a prediction (every error is caught, short timeouts, no retries; tests cover a broken table);
and it is off unless `REQUEST_LOG_TABLE` is set, so a local run or the Docker container needs
no AWS account. What it is not yet: the entries have no outcome, because nobody reports back
whether a job failed, so they show what the service answered and how often it flagged, not how
accurate it was.

**Experiment tracking.** [`experiments/track_mlflow.py`](experiments/track_mlflow.py) repeats the
time-based cross-validation for several regularisation strengths and logs each as an
[MLflow](https://mlflow.org/) run (parameters, AUC per validation week, threshold, cost); for
the committed configuration it also logs the test metrics and the model file, and stops if the
validation AUC differs from the saved one. MLflow is an optional dependency group, so a plain
`uv sync`, the tests and the Docker image do not install it.

```bash
uv run --group tracking python experiments/track_mlflow.py
uv run --group tracking mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://localhost:5000
```

The three strengths it compares by default give mean AUCs of 0.9120 (C = 0.01), 0.9126 (C = 0.1,
the committed model) and 0.9126 (C = 1): the choice of C hardly matters here. The runs are
stored in a local SQLite file that is not committed.

**Retraining loop: release gate, scheduled retraining, drift alert.** The pieces above are tied
together so that a new model reaches the service only after two checks.

```
weekly schedule ──> train a candidate ──> release gate ──> drift check ──> artifacts + email on failure
                                              │
                                              │ passed, and the candidate is a different model
                                              ▼
              ./deploy/release.sh (gate again + tests) ──> ./deploy/update.sh ──> live checks ──> keep, or roll back
```

* **Release gate.** The question for a release is "is it worse than what is running?".
  [`monitoring/paired_gate.py`](monitoring/paired_gate.py) lets both models score the same
  jobs of the normal test week and computes the *difference* in AUC, Brier score and cost, with
  an interval from resampling whole users ([`monitoring/paired.py`](monitoring/paired.py)).
  The candidate is blocked only if a whole interval is on the bad side by more than a small
  margin (AUC 0.002, Brier 0.001, cost 2 per 1,000 jobs).
  [`monitoring/release_gate.py`](monitoring/release_gate.py) adds that both models were
  evaluated the same way and turns it into the decision *blocked*, *same* or *release*.
  Two lessons are built in. A fixed tolerance on two separately computed numbers does not
  work: the AUC of this week has an interval of 0.82 to 0.91, so a tolerance of 0.01 is inside
  the noise (the first version of the gate did this, and it is still the fallback when only the
  metrics files are available). And an interval alone is too sharp: the same model retrained
  on other hardware is worse by 0.00001 in every resample, hence the margin. What stays
  imperfect: with eight weeks of data the gate looks at a week this README also reports as a
  test result; a production system would use the newest labelled week, as the replay below does.
* **Scheduled retraining.** [`.github/workflows/retrain.yml`](.github/workflows/retrain.yml)
  runs every Monday and on demand: it downloads the trace, trains a candidate from scratch,
  runs the release gate and keeps the candidate and the reports as artifacts of the run.
* **Scheduled drift check with an alert.** The same workflow runs
  `monitoring/drift.py --fail-on-alert`, which fails when the predicted probabilities of the
  newest week have shifted beyond the alert level. A failed run makes GitHub email the
  repository owner, so no mail service, secret or address is needed. Shifts of single features
  are only printed as warnings, because a few of them cross the level in almost every week.
* **Release.** `./deploy/release.sh candidate` runs the gate again, replaces the committed
  model, runs all tests against it and puts the old model back if they fail.
* **Automatic deployment with rollback.** When the gate and the drift check passed and the
  candidate is a new model, the `deploy` job of the workflow releases it. "New" means not the
  committed model again up to numerical noise: the same data trained on GitHub's Linux machines
  moves the fourth decimal of a probability, which the gate now recognises as the same model.
  An automatic release leaves out the four tests that pin numbers quoted in this README (marker
  `documented`), since a new model changes them by design. The steps: `release.sh`, then [`deploy/update.sh`](deploy/update.sh) builds the image,
  updates the Lambda function and checks the live service twice: the smoke test, and
  [`deploy/live_parity.py`](deploy/live_parity.py), which sends ten recorded requests and
  compares the answers with what the model in the checkout predicts. If either check fails the
  function goes back to the image it ran before, and the run fails (which is the email alert).
* **No stored key.** The job gets a short-lived AWS token through OpenID Connect.
  [`deploy/github_deploy_role.sh`](deploy/github_deploy_role.sh) creates the role it assumes:
  it can be assumed only by this repository's `main` branch (not by a pull request or a fork),
  and it may only push images to the one ECR repository and update the code of the one
  function. It cannot create or delete anything. Only the `deploy` job has the permission to
  request the token.

```bash
uv run python train.py --output candidate/model.bin --test-cases candidate/api_cases.json
uv run python monitoring/release_gate.py --candidate candidate/metrics.json    # exit code 1 = blocked
uv run python monitoring/drift.py --output candidate/drift --fail-on-alert     # exit code 2 = alert
./deploy/release.sh candidate
./deploy/update.sh                                                             # exit code 1 = rolled back
```

What this does and does not show: the trace is a fixed recording, so every scheduled run trains
the same model, the gate reports a tie and the deployment is skipped as "nothing new to
release"; the `force_deploy` input of the workflow runs it anyway. The blocked path is
exercised by the tests and by running the drift check on the burst week (`--week 6`, or the
`drift_week` input). The rollback was rehearsed for real: with one expected answer changed on
purpose, `update.sh` deployed the image, saw one of ten live answers differ, put the previous
image back and ended with exit code 1. One thing to know: the workflow never commits, so after
an automatic release the running model would be the candidate stored with that run until
someone commits it. With a live source of new jobs the same loop would see real change.

**Week-by-week replay: would the loop have made good decisions?** The scheduled retraining
always sees the same recording, so it cannot show a real decision. [`monitoring/replay.py`](monitoring/replay.py)
feeds the recording in one week at a time. The first model is trained on weeks 0 and 1; at the
end of weeks 3, 4, 5 and 6 each policy decides which model serves the following week, using
only outcomes known at that moment, and is then scored on that following week.

* **Never retrain**: the first model for ever.
* **Retrain every week**: train on everything known and deploy it, unchecked.
* **Gated**: the loop of this project. A candidate is compared with the serving model on the
  newest week, which neither was trained on. If the scores of that week drifted beyond the
  alert level (PSI of 0.25 or more) the policy **stops** and leaves the decision to a person;
  if the candidate is worse in the paired comparison of the release gate it **keeps** the
  serving model; otherwise it **replaces** it. The stop rule was fixed before the results were
  looked at. The "worse" rule was changed afterwards, from fixed tolerances to the paired
  comparison, when a review showed the tolerances to be inside the noise; the four decisions
  are the same under both.

| Served week | 4 | 5 | 6 (burst) | 7 | Mean AUC | Failures among the riskiest 10% of jobs (mean) |
|---|---|---|---|---|---|---|
| Never retrain | 0.906 | 0.898 | 0.953 | 0.842 | 0.900 | 33.0% |
| Retrain every week | 0.909 | 0.904 | 0.961 | 0.862 | 0.909 | 33.9% |
| Gated (release gate + drift stop) | 0.909 | 0.899 | 0.959 | 0.853 | 0.905 | 33.6% |
| Gated, without the drift stop | 0.909 | 0.899 | 0.959 | 0.854 | 0.905 | 33.7% |
| Rule: the group's recent failure rate | 0.795 | 0.814 | 0.888 | 0.759 | 0.814 | 24.8% |
| Random order | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 10.0% |

What it shows, stated plainly ([full report](monitoring/replay_report.md), with the 5% and 20%
budgets):

* **Retraining helps, by about 0.01 AUC, and the gate did not beat retraining blindly.** The gate
  never had a bad candidate to block: it replaced the model three times and stopped once. What
  it costs is visible: a candidate has to be judged on a week it was not trained on, so the
  gated policy serves a model that is one week older (0.899 against 0.904 in week 5).
  None of these gaps is large next to the uncertainty of a single week (about 0.04 either way
  when users are resampled): the honest reading is "retraining did not hurt and probably helped
  a little", not a ranking of the policies.
* **The drift stop fired exactly once, at the end of the burst week (PSI 0.76), and it was a
  false alarm for the model.** Stopping kept a model two weeks old for week 7 (0.853); replacing
  would have given 0.854, which is the same within any reasonable error, and the unchecked
  model trained on the burst week itself did best (0.862). Drift said "the jobs changed", not "the model got worse". That is why the stop asks
  a person instead of deciding: the same signal can mean broken data, where keeping the old
  model is right, or a changed world, where a new model is needed.
* **Every policy with a model beats the rule by a wide margin**; in week 6 nothing does, because
  half of all jobs fail and the top of any ranking is full of failures.
* Four decision points on one trace are an illustration of the method, not evidence that one
  policy is better in general. A gate earns its keep on the day a retrain goes wrong, which did
  not happen here; the tests show that it blocks such a candidate.

```bash
uv run python monitoring/replay.py       # needs the raw trace, about 20 seconds
```

### SQL, a simulated A/B test, quality without outcomes, live monitoring

Four additions made after the submission. None of them changes the model or what the service
answers.

**The trace in SQL** ([`sql/`](sql/), results in [`sql/report.md`](sql/report.md)). DuckDB reads
the raw CSV files directly; eight queries answer the questions of section 2 and 3 again in SQL
(joins, window functions, `QUALIFY`, conditional aggregation, percentiles). The one that
matters is [`07_point_in_time_feature.sql`](sql/queries/07_point_in_time_feature.sql): the
user's failure rate of the last 7 days *as it was known at submission*, where the whole point
is one join condition (`e.known_at < q.start_time`, not `e.start_time < q.start_time`). The
tests run the SQL and `features.py` on the same made-up trace and require equal values, and on
the real trace the SQL reproduces the published counts (968,259 jobs, 57,591 without a final
status, 29.5% from one user). Query 4 shows the burst week in one table: that week the largest
user submits 108,366 jobs and 78% of them fail, while everyone else stays at 15%.

```bash
uv run python sql/run.py                  # needs the raw trace, a few seconds
```

**A simulated A/B test** ([`monitoring/ab_test.py`](monitoring/ab_test.py),
[report](monitoring/ab_test_report.md)). Question: if 10% of the jobs get a pre-flight check,
does choosing them with the model prevent more failures than choosing them with the rule? It is
a simulation and says so: the trace does not record what a check would change, so "a check
prevents 50% of the failures among checked jobs" is an assumption (25% and 100% are also
shown). Jobs, outcomes and rankings are real. Because both policies can be applied to every job,
the true difference is known (10.2 fewer failures per 1,000 jobs on the normal week), and the
test designs can be judged by how often they find it, over 1,000 random assignments of users
(100 when jobs are randomised):

| Design (normal week) | Typical estimate (5th to 95th percentile) | Ships the model | False alarms in an A/A test |
|---|---|---|---|
| Randomise users, compare the arms | -80 to +58 | 20% | 22% (should be 5%) |
| The same without the largest user | -75 to +48 | 6% | 3% |
| Randomise users, and rank the treatment arm's jobs with the rule as well ("shadow") | -15 to -9 | 92% | n/a |
| Randomise jobs | -14 to -7 | 100% | 6% |

What this shows: (1) the textbook design fails here. Users differ so much in how often their
jobs fail that the arms differ by chance far more than the policies do; it would take about 140
such weeks to find the effect. (2) One user with 29.5% of the jobs breaks the statistics
themselves: the A/A test raises a false alarm 22% of the time, and in the burst week, where
that user is 56% of the traffic, every single interval misses the truth. An A/A test before
the real one is how this is caught. (3) Randomising jobs is precise but answers a different
question: it assumes users do not react to their jobs being checked. (4) Ranking the
treatment arm's jobs with the rule as well ("shadow") removes the noise, because the users' own
failure rates cancel; this is the idea of the paired release gate above. But be clear about
what it measures: only which policy *picks* better jobs. It needs no experiment at all, and
the effect of a check is plugged in, not measured (it ships the model 92% of the time whatever
effect is assumed). Whether checks prevent anything, and whether users change their behaviour,
can only come from comparing the arms, and that comparison is the one without power here. So the
honest conclusion is a split: decide *model or rule* offline on the same jobs, and plan the
live experiment for the one thing it alone can measure, the effect of checking, with a metric
that does not carry the users' base rates (for example failures among the checked jobs only),
with an A/A run first and with the largest user handled separately.

```bash
uv run python monitoring/ab_test.py       # needs the raw trace, about 10 minutes on one core
```

**Quality without outcomes** ([`monitoring/label_free.py`](monitoring/label_free.py),
[report](monitoring/label_free_report.md)). The live service never learns whether a job failed.
Confidence-based performance estimation (CBPE, documented by the open-source library
[NannyML](https://nannyml.readthedocs.io/en/main/how_it_works/performance_estimation.html))
rests on one idea: a calibrated probability already says how likely each answer is right, so
the expected value of a metric can be computed from the scores alone. NannyML builds an
expected confusion matrix per threshold; this project computes the expected AUC directly as
the weighted share of correctly ordered pairs, in about 20 lines, and checks it on past weeks,
where the truth is known:

| Week | AUC estimated without outcomes | Real AUC | Error |
|---|---|---|---|
| 3 | 0.910 | 0.886 | +0.024 |
| 4 | 0.898 | 0.909 | -0.011 |
| 5 | 0.904 | 0.899 | +0.004 |
| 6 (burst) | 0.944 | 0.959 | -0.015 |
| 7 | 0.889 | 0.854 | +0.035 |

The estimate is within 0.035 every week (0.018 on average), about as large as the uncertainty
of a week's real AUC. So it is a usable early signal ("the model is somewhere near 0.9, not at
0.6") days before outcomes arrive, and not precise enough to decide a release. It is most wrong
in week 7, right after the burst, and too optimistic there: the method assumes that the relation
between features and outcome did not change, and the tests show that it cannot notice when it
does.

```bash
uv run python monitoring/label_free.py    # needs the raw trace, about 30 seconds
```

**Live monitoring** ([`deploy/monitoring.sh`](deploy/monitoring.sh)). One CloudWatch dashboard
(requests, error rate, answer time as median, p95 and slowest, run time inside the function,
writes to the request log) and three alarms, built only from metrics AWS records for a function
URL anyway, so the function and its image are untouched. Three choices worth explaining:
the error alarm counts HTTP 5xx answers as the caller saw them (`Url5xxCount`), because
Lambda's own `Errors` metric stays at zero when the app answers 500; the latency alarm
watches the median over 15 minutes, because a cold start takes 5 to 7 seconds and happens
after every idle period; and missing data counts as healthy, because no traffic is the normal
state of this service. [`monitoring/live_metrics.py`](monitoring/live_metrics.py) writes the
same numbers as a table. What none of this watches is whether the predictions are right; that
is what the drift report, the estimate above and the replay are for.

Created on 2026-12-29: the dashboard and the three alarms exist in the account, and the alert
path was exercised with `./deploy/monitoring.sh test`, which sets the error alarm to ALARM by
hand (the service itself was not broken to test it, so a real 5xx reaching the alarm is not
demonstrated). The alarms notify by email through an SNS topic. The first table
([`monitoring/live_metrics.md`](monitoring/live_metrics.md)): 162 requests in two days, none
answered with a server error, 4 rejected as invalid, median answer time 23 to 74 ms inside AWS,
slowest 20 to 29 seconds on first requests after a deployment. Almost all of that traffic is
this project's own checks.

The request log is covered in SQL as well ([`sql/live_requests.py`](sql/live_requests.py),
[result](sql/live_requests_report.md)): 68 logged predictions, 65% flagged, 13 distinct answers.
That last number says what the data is: the same example jobs sent again and again by smoke
tests. It proves the path from a live request to a SQL result, nothing about real users.

### Related work

* **Performance without labels.** CBPE assumes calibrated probabilities and no concept drift
  (see above). A follow-up by NannyML's authors, "Estimating Model Performance Under Covariate
  Shift Without Labels" (Białek, Kivimäki, Kuberski, Perrakis,
  [arXiv 2401.08348](https://arxiv.org/abs/2401.08348)), proposes PAPE, which learns the
  correction for covariate shift from data. Neither can see a changed relation between
  features and outcome, which is what happened in this trace after the burst week.
* **Reusing old models instead of retraining.** "Can We Recycle Our Old Models? An Empirical
  Evaluation of Model Selection Mechanisms for AIOps Solutions" (Lyu, Li, Li, Hassan,
  [arXiv 2505.02961](https://arxiv.org/abs/2505.02961)) reports, on traces from Google and
  Alibaba and on disk data, that choosing among previously built models, preferring recent
  ones, can beat periodic retraining. The replay above only ever keeps one model; keeping a
  small pool and choosing per week is a natural extension.

* **Model update strategies on this trace.** A study of how to keep AIOps models up to date
  ([arXiv 2311.03213](https://arxiv.org/pdf/2311.03213)) compares keeping an old model, periodic
  retraining, retraining when a change is detected and ensembles, among others for job failure
  prediction on the same Alibaba trace, using signals from the first minutes of a running job. The replay
  above asks the same question for a model that predicts at submission time. The numbers are
  not comparable: the jobs kept, the features and the splits differ.
* **Prediction at submission time is not new.** A study of online job failure prediction on a
  supercomputer ([arXiv 2308.15481](https://arxiv.org/abs/2308.15481v1)) uses only what is known
  when a job is submitted and retrains daily on recent data.
* **Use risk to decide what to check.** Microsoft's SuperBench ([arXiv 2402.06194](https://arxiv.org/html/2402.06194v2))
  estimates the risk of an incident first and validates hardware only when it is worth it; the
  "share of failures among the riskiest 5%, 10%, 20%" view above follows that way of reporting.
* **What the industry ships** handles failures after they happen or checks machines before a
  run: [NVIDIA NVSentinel](https://github.com/NVIDIA/NVSentinel) (detection, remediation and
  preflight checks) and
  [Amazon SageMaker HyperPod](https://aws.amazon.com/blogs/machine-learning/introducing-workload-recovery-and-expanded-infrastructure-checks-on-amazon-sagemaker-hyperpod/)
  (workload recovery and infrastructure checks). This project is far smaller; what it adds is a
  per-job risk at submission time, evaluated without leakage, that could decide which jobs get
  such a check.

## 11. Limitations and next steps

* **One cluster, two months.** One user submits 29.5% of the jobs used for modelling, so results
  are also reported without that user.
* **High probabilities are overconfident, and ranking inside one user is weak** (section 3:
  jobs scored 0.7 and above fail 65% of the time on a normal week; AUC within a user is about
  0.66). Use the output to decide which jobs get a cheap check first, not as a literal
  probability at the top end.
* **No ground truth comes back.** The live service logs what it answered, but nobody reports
  whether a job failed, so accuracy in production cannot be measured, only estimated from the
  scores (section 10: within about 0.035 AUC on past weeks, and blind to a changed world).
* **The label is a status, not a cause.** The model cannot tell a bug in the user's code from an
  infrastructure problem.
* **Users without recent history are the weak spot.** For jobs of a user with no outcome known
  from the last 7 days the ranking is poor (AUC 0.64 on 1,100 test jobs). In this trace two out
  of three such jobs fail, which is not the failure rate of first jobs in general.
* **Assumptions.** When a failure becomes known (3 hours after submission if the trace has no end
  time) and the cost ratio of 5 are assumptions. The notebook shows that a model retrained under
  other delays (1 to 24 hours) performs the same as long as submissions are tracked; the saved
  model itself assumes the 3-hour rule.
* **Static history in the service.** The service ships a snapshot of the history at the end of
  the trace and does not compute the history features itself. A production system would keep
  these counters up to date in a feature store, and would have to prove that its online counters
  equal the offline ones: the tests here pin the request features and the model, not that.

Next steps for a production version: live history counters, new data arriving every week, and
a rolling recalibration of the probabilities on the last week or two (checked in the replay before it goes live), features relative to a user's own baseline with the AUC inside a user as a second measure, an explicit "not enough history" answer for unknown users instead of a confident-looking number, and a model hash in `/model-info` so that an automatically released model can be traced. The drift report, the request log, the
experiment tracking and the retraining loop of section 10 are the building blocks for that. Two
steps are still missing: the drift report reads the fixed recording, not the request log (the
log would first need the outcome of each job reported back), and a passed gate deploys to all
traffic at once, where a production system would start with a small share.

## 12. Where to find each evaluation criterion

| Criterion | Where |
|---|---|
| Problem description | [Section 1](#1-problem-description) of this README |
| EDA | `notebook.ipynb`, sections 2 and 3: value ranges, missing values, target analysis, leakage audit, feature importance (mutual information, correlation) |
| Model training | `notebook.ipynb`, sections 4 to 7: baselines, logistic regression, decision tree, random forest and XGBoost, each tuned; model-based feature importance; ablations |
| Exporting notebook to script | [`train.py`](train.py) |
| Reproducibility | [Section 6](#6-reproduce-data-notebook-training): one command downloads the data, one trains the model |
| Model deployment | [`predict.py`](predict.py) (FastAPI), [section 7](#7-run-the-prediction-service); also a page for people (`/ui`) and an explanation of each answer (`/explain`) |
| Dependency and environment management | `pyproject.toml`, `uv.lock`, [section 5](#5-setup-dependencies-and-virtual-environment) |
| Containerization | [`Dockerfile`](Dockerfile), [section 8](#8-docker) |
| Cloud deployment | [`deploy/`](deploy), [section 9](#9-cloud-deployment-on-aws-lambda): deployed on AWS Lambda; live URL, test-call image, and deployment, smoke-test and teardown scripts |

## 13. Licenses and acknowledgements

The code and documentation of this repository are released under the [MIT License](LICENSE).
The data is not: it keeps its own license, described here.

The trace is published by Alibaba Group under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/)
(CC BY 4.0). The raw trace is not stored in this repository; `download_data.py` fetches it from
the publishers. Two small files here are derived from the trace and are shared under the same
license, with changes: `model/model.bin` contains aggregated history counters for the users and
job groups that were active in the last week of the trace (under the anonymised ids of the
trace), and `tests/fixtures/api_cases.json` contains 40 job requests taken from the trace and
converted to the request format of the service.

If you use the trace, please cite the paper that introduced it:

> Qizhen Weng, Wencong Xiao, Yinghao Yu, Wei Wang, Cheng Wang, Jian He, Yong Li, Liping Zhang,
> Wei Lin, and Yu Ding. *MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale
> Heterogeneous GPU Clusters.* 19th USENIX Symposium on Networked Systems Design and
> Implementation (NSDI '22), 2022.

Thanks to [DataTalks.Club](https://datatalks.club/) and Alexey Grigorev for the ML Zoomcamp course.
