# Diagnostics of the committed model

Written by `monitoring/diagnostics.py`. Normal test week: week 7, 113,887 jobs.

## 1. How sure is one week's number?

Intervals from resampling whole users (719 users in week 7, 300 resamples).

* ROC AUC, normal test week: 0.854 (95% interval 0.822 to 0.905)
* ROC AUC, both test weeks: 0.943 (95% interval 0.871 to 0.949)
* Brier score, normal test week: 0.109 (95% interval 0.074 to 0.135)

## 2. Calibration on the normal test week, fixed bins

| Predicted probability | Jobs | Mean predicted | Observed failure rate |
|---|---|---|---|
| 0.0 to 0.1 | 64,803 | 0.04 | 0.04 |
| 0.1 to 0.2 | 19,969 | 0.14 | 0.18 |
| 0.2 to 0.3 | 7,847 | 0.24 | 0.30 |
| 0.3 to 0.4 | 4,351 | 0.34 | 0.42 |
| 0.4 to 0.5 | 2,646 | 0.45 | 0.38 |
| 0.5 to 0.6 | 2,701 | 0.55 | 0.54 |
| 0.6 to 0.7 | 2,042 | 0.65 | 0.53 |
| 0.7 to 0.8 | 2,388 | 0.75 | 0.58 |
| 0.8 to 0.9 | 2,065 | 0.85 | 0.44 |
| 0.9 to 1.0 | 5,075 | 0.96 | 0.76 |

* 0.7 and above: 9,528 jobs, mean predicted 0.88, observed 0.65. 57% of them belong to the largest user, whose failure rate in this week is 22%; among these high-score jobs 56% of the largest user's and 76% of the other users' jobs failed.
* 0.7 to 0.9: 4,453 jobs, observed 0.52. 0.9 and above: 5,075 jobs, observed 0.76.
* Brier score 0.1091; always predicting the week's own failure rate gives 0.1443.
* Isotonic recalibration fitted on the out-of-fold predictions of the validation weeks: Brier 0.1072; the same jobs (0.7 and above before) then get a mean of 0.84 against 0.65 observed.

## 3. Ranking inside one user

* Overall AUC of the week: 0.854
* AUC inside each user (217 users with at least 30 jobs and both outcomes, 106,303 jobs): mean 0.656, median 0.667, weighted by jobs 0.707

## 4. Jobs the model was never evaluated on

* 57,591 of 968,259 jobs in the modelling period (5.9%; 3.6% to 8.0% per week) have no final status and are left out.
* 496 jobs with a final status are left out because their request was not fully recorded.
