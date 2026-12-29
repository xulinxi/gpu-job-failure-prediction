# Simulated A/B test: model against rule for choosing the jobs to check

Written by `monitoring/ab_test.py`. **A simulation**: the effect of a check is assumed (a check prevents 50% of the failures among checked jobs unless stated otherwise); the jobs, the outcomes and both rankings are real.

Both arms check 10% of their jobs. Metric: failures not prevented per 1,000 jobs, B minus A (negative = the model is better). Each row repeats the test over 1,000 random assignments (a tenth of that when randomising jobs).

## Normal week (week 7)

113,887 jobs of 719 users, failure rate 17.5%, the largest user submits 29.5% of them.

| Test | True difference | Estimates (5th to 95th percentile) | Half-width of the 95% interval | Ships B | Says B is worse | Interval contains the truth |
|---|---|---|---|---|---|---|
| A/B, randomised by user | -10.2 | -80.3 to +58.2 | 59.2 | 20% | 9% | 73% |
| A/A, randomised by user | +0.0 | -66.7 to +67.0 | 63.3 | 11% | 11% | 78% |
| A/B by user, with A in shadow on the same jobs | -10.2 | -15.2 to -8.7 | 8.5 | 92% | 0% | 100% |
| A/B, randomised by job | -10.2 | -14.1 to -6.9 | 3.9 | 100% | 0% | 93% |
| A/A, randomised by job | +0.0 | -3.8 to +3.6 | 4.0 | 5% | 1% | 94% |

Weeks like this one until the plain user-randomised test finds the difference four times out of five: about 140.

## Normal week without the largest user

80,325 jobs of 718 users, failure rate 15.5%, the largest user submits 8.1% of them.

| Test | True difference | Estimates (5th to 95th percentile) | Half-width of the 95% interval | Ships B | Says B is worse | Interval contains the truth |
|---|---|---|---|---|---|---|
| A/B, randomised by user | -12.8 | -75.3 to +48.0 | 65.6 | 6% | 1% | 95% |
| A/A, randomised by user | +0.0 | -63.3 to +59.9 | 70.7 | 2% | 1% | 97% |
| A/B by user, with A in shadow on the same jobs | -12.8 | -15.6 to -10.3 | 10.8 | 83% | 0% | 100% |
| A/B, randomised by job | -12.8 | -17.0 to -9.2 | 4.3 | 100% | 0% | 92% |
| A/A, randomised by job | +0.0 | -4.2 to +3.8 | 4.5 | 5% | 1% | 94% |

Weeks like this one until the plain user-randomised test finds the difference four times out of five: about 67.

## Burst week (week 6)

191,793 jobs of 741 users, failure rate 50.7%, the largest user submits 56.5% of them.

| Test | True difference | Estimates (5th to 95th percentile) | Half-width of the 95% interval | Ships B | Says B is worse | Interval contains the truth |
|---|---|---|---|---|---|---|
| A/B, randomised by user | -1.0 | -489.9 to +469.6 | 230.1 | 51% | 49% | 0% |
| A/A, randomised by user | +0.0 | -473.7 to +470.5 | 230.7 | 51% | 49% | 0% |
| A/B by user, with A in shadow on the same jobs | -1.0 | -18.9 to -1.0 | 7.1 | 67% | 0% | 61% |
| A/B, randomised by job | -1.0 | -5.1 to +2.2 | 4.2 | 10% | 0% | 94% |
| A/A, randomised by job | +0.0 | -4.2 to +3.1 | 4.2 | 5% | 1% | 94% |

Weeks like this one until the plain user-randomised test finds the difference four times out of five: more than 1,000.

## How to read the rows

* The true difference ranks all jobs of the week together. In a test each arm ranks its own jobs, so when one user holds much of the traffic the arm with and the arm without that user have different true effects. That is why the shadow estimates of the burst week spread from the truth to far below it.
* The shadow row compares which jobs the two policies pick, on the same jobs. The effect of a check is plugged in there, not measured, so this row needs no experiment and says nothing about whether checks work or whether users react. Only the comparison between the arms can measure that.

## Sensitivity to the assumed effect of a check (normal week, randomised by user)

| Assumed effect | True difference | Plain test ships B | Weeks the plain test needs | With A in shadow: ships B |
|---|---|---|---|---|
| 25% | -5.1 | 13% | 568 | 92% |
| 50% | -10.2 | 20% | 140 | 92% |
| 100% | -20.4 | 31% | 34 | 92% |
