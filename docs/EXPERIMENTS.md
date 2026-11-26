# Experiment log

One row per local-judge run (appended automatically by `python -m eval.local_judge`). Score is the estimated automatic part out of 70.

| when | model | split | total/70 | RMSE/30 | CSI/15 | blur/10 | shocks/15 | mean SS | mean CSI skill | beats persistence d4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 11-26 10:54 | persistence | dev | 19.6 | 0.0 | 0.0 | 8.3 | 11.2 | -0.186 | -0.047 | False |
| 11-26 10:54 | climatology | dev | 10.0 | 0.0 | 0.0 | 10.0 | 0.0 | -0.042 | -0.054 | True |
| 11-26 10:54 | dap | dev | 41.8 | 16.8 | 3.7 | 10.0 | 11.2 | 0.067 | 0.025 | True |
| 11-26 10:59 | dap | dev | 41.8 | 16.8 | 3.7 | 10.0 | 11.2 | 0.067 | 0.025 | True |
| 11-26 11:51 | twin:smoke/twin.pt | dev | 26.2 | 4.9 | 0.0 | 10.0 | 11.2 | 0.020 | -0.013 | True |
| 11-26 12:10 | twin:smoke/twin.pt+calib+shockB | dev | 40.9 | 16.4 | 3.3 | 10.0 | 11.2 | 0.066 | 0.022 | True |
| 11-26 12:11 | twin:smoke/twin.pt | dev | 26.2 | 4.9 | 0.0 | 10.0 | 11.2 | 0.020 | -0.013 | True |
