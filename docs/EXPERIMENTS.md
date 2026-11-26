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
| 11-26 12:45 | twin:dev/twin_K8.pt | dev | 67.8 | 30.0 | 15.0 | 10.0 | 12.8 | 0.137 | 0.124 | True |
| 11-26 12:45 | twin:dev/twin_K8.pt | dev | 67.8 | 30.0 | 15.0 | 10.0 | 12.8 | 0.137 | 0.124 | True |
| 11-26 12:46 | twin:dev/twin_K8.pt+shockB | dev | 68.1 | 30.0 | 15.0 | 10.0 | 13.1 | 0.137 | 0.124 | True |
| 11-26 12:47 | twin:dev/twin_K8.pt+calib | dev | 67.0 | 30.0 | 15.0 | 10.0 | 12.0 | 0.140 | 0.127 | True |
| 11-26 12:47 | twin:dev/twin_K8.pt+calib+shockB | dev | 67.8 | 30.0 | 15.0 | 10.0 | 12.8 | 0.140 | 0.127 | True |
| 11-26 12:49 | twin:dev/twin_K8.pt+shockB | dev | 68.1 | 30.0 | 15.0 | 10.0 | 13.1 | 0.137 | 0.124 | True |
| 11-26 12:50 | twin:dev/twin_K8.pt+calib+shockB | dev | 67.8 | 30.0 | 15.0 | 10.0 | 12.8 | 0.140 | 0.127 | True |
| 11-26 12:51 | twin:dev/twin_K8.pt+calib+shockB | dev | 68.1 | 30.0 | 15.0 | 10.0 | 13.1 | 0.137 | 0.127 | True |
| 11-26 13:00 | dap@2012-2013 | dev | 45.8 | 21.4 | 3.2 | 10.0 | 11.2 | 0.086 | 0.021 | True |
| 11-26 13:00 | twin:dev/twin_K8.pt@2012-2013 | dev | 67.0 | 30.0 | 15.0 | 10.0 | 12.0 | 0.147 | 0.107 | True |
| 11-26 13:00 | dap@2015-2016 | dev | 47.8 | 21.8 | 4.8 | 10.0 | 11.2 | 0.087 | 0.032 | True |
| 11-26 13:01 | twin:dev/twin_K8.pt@2015-2016 | dev | 66.6 | 30.0 | 15.0 | 10.0 | 11.6 | 0.153 | 0.148 | True |
| 11-26 13:01 | dap@2019-2019 | dev | 45.3 | 21.0 | 3.1 | 10.0 | 11.2 | 0.084 | 0.021 | True |
| 11-26 13:01 | twin:dev/twin_K8.pt@2019-2019 | dev | 62.2 | 30.0 | 11.3 | 10.0 | 10.9 | 0.141 | 0.075 | True |
| 11-26 13:01 | dap@2020-2021 | dev | 41.8 | 16.8 | 3.7 | 10.0 | 11.2 | 0.067 | 0.025 | True |
| 11-26 13:02 | twin:dev/twin_K8.pt@2020-2021 | dev | 67.8 | 30.0 | 15.0 | 10.0 | 12.8 | 0.137 | 0.124 | True |
| 11-26 13:45 | twin:final/twin_K4.pt+calib | final | 68.1 | 30.0 | 15.0 | 10.0 | 13.1 | 0.139 | 0.123 | True |
| 11-26 13:46 | twin:final/twin_K8.pt+calib | final | 67.8 | 30.0 | 15.0 | 10.0 | 12.8 | 0.149 | 0.129 | True |
