# Estimating the model's quality without outcomes (CBPE), checked on past weeks

Written by `monitoring/label_free.py`. Model trained on weeks 0..w-2, calibrated on week w-1, week w estimated from the scores alone and then compared with what really happened.

| Week | Jobs | AUC estimated without outcomes | Real AUC | Error | Failure rate estimated | Real failure rate |
|---|---|---|---|---|---|---|
| 3 | 95,720 | 0.910 | 0.886 | +0.024 | 14.5% | 14.0% |
| 4 | 99,501 | 0.898 | 0.909 | -0.011 | 19.4% | 20.6% |
| 5 | 120,876 | 0.904 | 0.899 | +0.004 | 22.0% | 21.5% |
| 6 | 191,793 | 0.944 | 0.959 | -0.015 | 47.5% | 50.7% |
| 7 | 113,887 | 0.889 | 0.854 | +0.035 | 21.0% | 17.5% |

Mean absolute error of the estimated AUC: 0.018 (largest: 0.035).
