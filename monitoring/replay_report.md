# Week-by-week replay of three update policies

Written by `monitoring/replay.py`. The first model is trained on weeks 0 and 1; at the end of weeks 3, 4, 5, 6 every policy decides which model serves the next week.
Four decision points on one trace: an illustration of the method, not proof that a policy is better in general.

## What the gated policy decided

| End of week | Serving model (trained on weeks) | Score PSI of the week | AUC on the week: serving | candidate | Difference (95% interval, users resampled) | Decision | Without the drift stop |
|---|---|---|---|---|---|---|---|
| 3 | 0 to 1 | 0.027 | 0.886 | 0.887 | +0.0005 (-0.0014 to +0.0031) | **replace** | replace |
| 4 | 0 to 2 | 0.019 | 0.910 | 0.910 | +0.0001 (-0.0011 to +0.0013) | **replace** | replace |
| 5 | 0 to 3 | 0.019 | 0.900 | 0.904 | +0.0042 (+0.0006 to +0.0062) | **replace** | replace |
| 6 | 0 to 4 | 0.760 | 0.960 | 0.961 | +0.0015 (-0.0026 to +0.0025) | **stop** | replace |

## ROC AUC on the week each policy served

| Policy | Week 4 | Week 5 | Week 6 | Week 7 | Mean | Mean without week 6 |
|---|---|---|---|---|---|---|
| Never retrain | 0.906 | 0.898 | 0.953 | 0.842 | 0.900 | 0.882 |
| Retrain every week | 0.909 | 0.904 | 0.961 | 0.862 | 0.909 | 0.891 |
| Gated (release gate + drift stop) | 0.909 | 0.899 | 0.959 | 0.853 | 0.905 | 0.887 |
| Gated, no drift stop | 0.909 | 0.899 | 0.959 | 0.854 | 0.905 | 0.887 |
| Rule: group's recent failure rate | 0.795 | 0.814 | 0.888 | 0.759 | 0.814 | 0.789 |
| Random order | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |

## Share of the week's failures among the 5% of jobs with the highest risk

| Policy | Week 4 | Week 5 | Week 6 | Week 7 | Mean | Mean without week 6 |
|---|---|---|---|---|---|---|
| Never retrain | 22.0% | 20.8% | 9.9% | 16.1% | 17.2% | 19.6% |
| Retrain every week | 22.3% | 21.1% | 9.7% | 20.9% | 18.5% | 21.4% |
| Gated (release gate + drift stop) | 22.3% | 21.0% | 9.9% | 19.0% | 18.0% | 20.8% |
| Gated, no drift stop | 22.3% | 21.0% | 9.9% | 20.6% | 18.4% | 21.3% |
| Rule: group's recent failure rate | 16.1% | 20.4% | 9.5% | 14.1% | 15.1% | 16.9% |
| Random order | 5.0% | 5.0% | 5.0% | 5.0% | 5.0% | 5.0% |

## Share of the week's failures among the 10% of jobs with the highest risk

| Policy | Week 4 | Week 5 | Week 6 | Week 7 | Mean | Mean without week 6 |
|---|---|---|---|---|---|---|
| Never retrain | 41.0% | 36.8% | 19.7% | 34.7% | 33.0% | 37.5% |
| Retrain every week | 41.8% | 37.8% | 19.6% | 36.3% | 33.9% | 38.7% |
| Gated (release gate + drift stop) | 41.6% | 37.4% | 19.7% | 35.7% | 33.6% | 38.2% |
| Gated, no drift stop | 41.6% | 37.4% | 19.7% | 35.9% | 33.7% | 38.3% |
| Rule: group's recent failure rate | 21.7% | 34.2% | 19.2% | 24.2% | 24.8% | 26.7% |
| Random order | 10.0% | 10.0% | 10.0% | 10.0% | 10.0% | 10.0% |

## Share of the week's failures among the 20% of jobs with the highest risk

| Policy | Week 4 | Week 5 | Week 6 | Week 7 | Mean | Mean without week 6 |
|---|---|---|---|---|---|---|
| Never retrain | 71.2% | 66.2% | 39.4% | 59.2% | 59.0% | 65.5% |
| Retrain every week | 71.5% | 68.9% | 39.3% | 63.4% | 60.8% | 67.9% |
| Gated (release gate + drift stop) | 71.5% | 67.4% | 39.4% | 59.9% | 59.5% | 66.3% |
| Gated, no drift stop | 71.5% | 67.4% | 39.4% | 60.1% | 59.6% | 66.3% |
| Rule: group's recent failure rate | 38.8% | 43.6% | 38.8% | 38.8% | 40.0% | 40.4% |
| Random order | 20.0% | 20.0% | 20.0% | 20.0% | 20.0% | 20.0% |

## Which model each policy served

| Policy | Week 4 | Week 5 | Week 6 | Week 7 |
|---|---|---|---|---|
| Never retrain | weeks 0 to 1 | weeks 0 to 1 | weeks 0 to 1 | weeks 0 to 1 |
| Retrain every week | weeks 0 to 3 | weeks 0 to 4 | weeks 0 to 5 | weeks 0 to 6 |
| Gated (release gate + drift stop) | weeks 0 to 2 | weeks 0 to 3 | weeks 0 to 4 | weeks 0 to 4 |
| Gated, no drift stop | weeks 0 to 2 | weeks 0 to 3 | weeks 0 to 4 | weeks 0 to 5 |

Jobs and failure rate of the served weeks: week 4: 99,501 jobs, 20.6% failed, week 5: 120,876 jobs, 21.5% failed, week 6: 191,793 jobs, 50.7% failed, week 7: 113,887 jobs, 17.5% failed.

The rule gives many jobs the same value; jobs with equal values are taken in the order of submission.
