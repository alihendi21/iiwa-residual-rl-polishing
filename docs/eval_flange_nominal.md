Evaluation (flange_nominal conditions, 100 episodes, test seeds 100000..100099); mean ± 95% CI

| metric | baseline | approach_4 | approach_8 | residual_sac | residual_sac_hybrid |
|---|---|---|---|---|---|
| force_rmse | 0.0825 ± 0.0081 | 0.0817 ± 0.0082 | 0.0797 ± 0.0084 | 0.0685 ± 0.0059 | 0.068 ± 0.0059 |
| force_mae | 0.0383 ± 0.0023 | 0.0382 ± 0.0023 | 0.0383 ± 0.0023 | 0.0372 ± 0.0018 | 0.037 ± 0.0017 |
| in_band | 1 ± 3.8e-05 | 1 ± 4e-05 | 1 ± 4e-05 | 1 ± 3.6e-05 | 1 ± 3.8e-05 |
| impact_peak | 10.4 ± 0.0051 | 10.3 ± 0.0049 | 12 ± 0.71 | 10.3 ± 0.0068 | 10.3 ± 0.0066 |
| sweep_peak | 10.8 ± 0.17 | 10.8 ± 0.18 | 10.8 ± 0.17 | 10.8 ± 0.18 | 10.8 ± 0.18 |
| contact_loss_ms | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| approach_time | 1.01 ± 0.027 | 0.498 ± 0.015 | 0.252 ± 0.011 | 1.71 ± 0.047 | 0.498 ± 0.015 |
| cycle_time | 7.96 ± 0.027 | 7.45 ± 0.015 | 7.2 ± 0.011 | 8.66 ± 0.047 | 7.45 ± 0.015 |
| lateral_err_max_mm | 0.419 ± 0.018 | 0.42 ± 0.018 | 0.392 ± 0.019 | 0.42 ± 0.018 | 0.42 ± 0.018 |
| removal_cv | 0.0163 ± 0.0024 | 0.0164 ± 0.0023 | 0.0162 ± 0.0024 | 0.0143 ± 0.002 | 0.0143 ± 0.002 |
| removal_out_of_band | 0.00059 ± 0.00069 | 0.000548 ± 0.00063 | 0.000506 ± 0.00058 | 0 ± 0 | 0 ± 0 |
| removal_min | 0.94 ± 0.012 | 0.94 ± 0.012 | 0.939 ± 0.012 | 0.947 ± 0.01 | 0.946 ± 0.01 |
| removal_max | 1.08 ± 0.01 | 1.08 ± 0.011 | 1.08 ± 0.011 | 1.06 ± 0.0084 | 1.06 ± 0.0085 |
| completed | 1 | 1 | 1 | 1 | 1 |

### Paired difference residual_sac − baseline (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac − baseline (mean) | 95 % CI | residual_sac better on |
|---|---|---|---|
| force_rmse | -0.01398 | [-0.0164, -0.0116] | 95 % of parts |
| force_mae | -0.001066 | [-0.00179, -0.000331] | 59 % of parts |
| in_band | +1.626e-06 | [-3.25e-06, +8.13e-06] | 2 % of parts |
| impact_peak | -0.08051 | [-0.0879, -0.0733] | 97 % of parts |
| sweep_peak | +0.02104 | [+0.00953, +0.0347] | 29 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +0.7042 | [+0.682, +0.728] | 0 % of parts |
| cycle_time | +0.7042 | [+0.682, +0.727] | 0 % of parts |
| lateral_err_max_mm | +0.0007749 | [+0.000433, +0.00111] | 30 % of parts |
| removal_cv | -0.00204 | [-0.00242, -0.00168] | 97 % of parts |
| removal_out_of_band | -0.0005902 | [-0.00135, +0] | 3 % of parts |
| removal_min | +0.0072 | [+0.0056, +0.00902] | 79 % of parts |
| removal_max | -0.01226 | [-0.0146, -0.01] | 96 % of parts |

### Paired difference residual_sac − approach_4 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac − approach_4 (mean) | 95 % CI | residual_sac better on |
|---|---|---|---|
| force_rmse | -0.01319 | [-0.0157, -0.0107] | 90 % of parts |
| force_mae | -0.0009471 | [-0.00174, -0.000135] | 56 % of parts |
| in_band | +6.504e-06 | [+1.63e-06, +1.3e-05] | 4 % of parts |
| impact_peak | -0.06582 | [-0.0732, -0.0583] | 98 % of parts |
| sweep_peak | +0.02188 | [+0.0102, +0.0355] | 26 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +1.213 | [+1.18, +1.25] | 0 % of parts |
| cycle_time | +1.213 | [+1.18, +1.25] | 0 % of parts |
| lateral_err_max_mm | +0.000279 | [-0.00156, +0.00207] | 43 % of parts |
| removal_cv | -0.002077 | [-0.00245, -0.00172] | 98 % of parts |
| removal_out_of_band | -0.000548 | [-0.00127, +0] | 3 % of parts |
| removal_min | +0.007372 | [+0.00577, +0.00914] | 88 % of parts |
| removal_max | -0.01249 | [-0.0149, -0.0102] | 97 % of parts |

### Paired difference residual_sac − approach_8 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac − approach_8 (mean) | 95 % CI | residual_sac better on |
|---|---|---|---|
| force_rmse | -0.01126 | [-0.014, -0.00866] | 72 % of parts |
| force_mae | -0.00103 | [-0.0018, -0.00024] | 57 % of parts |
| in_band | +1.626e-06 | [-4.88e-06, +8.13e-06] | 3 % of parts |
| impact_peak | -1.757 | [-2.5, -1.09] | 78 % of parts |
| sweep_peak | +0.02105 | [+0.00763, +0.036] | 30 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +1.459 | [+1.42, +1.5] | 0 % of parts |
| cycle_time | +1.459 | [+1.41, +1.5] | 0 % of parts |
| lateral_err_max_mm | +0.02848 | [+0.0257, +0.031] | 2 % of parts |
| removal_cv | -0.001973 | [-0.00236, -0.00161] | 96 % of parts |
| removal_out_of_band | -0.0005058 | [-0.00114, +0] | 3 % of parts |
| removal_min | +0.007865 | [+0.00637, +0.0095] | 92 % of parts |
| removal_max | -0.012 | [-0.0145, -0.00967] | 92 % of parts |

### Paired difference residual_sac_hybrid − baseline (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac_hybrid − baseline (mean) | 95 % CI | residual_sac_hybrid better on |
|---|---|---|---|
| force_rmse | -0.0145 | [-0.0169, -0.0122] | 99 % of parts |
| force_mae | -0.001316 | [-0.00208, -0.000545] | 58 % of parts |
| in_band | -1.626e-06 | [-8.13e-06, +3.25e-06] | 1 % of parts |
| impact_peak | -0.09504 | [-0.103, -0.0872] | 98 % of parts |
| sweep_peak | +0.01475 | [+0.00454, +0.0268] | 33 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | -0.5089 | [-0.522, -0.497] | 100 % of parts |
| cycle_time | -0.5089 | [-0.522, -0.496] | 100 % of parts |
| lateral_err_max_mm | +0.000625 | [-0.000841, +0.0021] | 57 % of parts |
| removal_cv | -0.002018 | [-0.0024, -0.00166] | 96 % of parts |
| removal_out_of_band | -0.0005902 | [-0.00135, +0] | 3 % of parts |
| removal_min | +0.006738 | [+0.00507, +0.00849] | 71 % of parts |
| removal_max | -0.01192 | [-0.0142, -0.0097] | 95 % of parts |

### Paired difference residual_sac_hybrid − approach_4 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac_hybrid − approach_4 (mean) | 95 % CI | residual_sac_hybrid better on |
|---|---|---|---|
| force_rmse | -0.01371 | [-0.0162, -0.0113] | 98 % of parts |
| force_mae | -0.001197 | [-0.00198, -0.0004] | 52 % of parts |
| in_band | +3.252e-06 | [+0, +8.13e-06] | 2 % of parts |
| impact_peak | -0.08036 | [-0.0863, -0.0747] | 100 % of parts |
| sweep_peak | +0.01559 | [+0.0061, +0.0271] | 36 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +0 | [+0, +0] | 0 % of parts |
| cycle_time | +0 | [+0, +0] | 0 % of parts |
| lateral_err_max_mm | +0.0001291 | [+1.75e-05, +0.000238] | 47 % of parts |
| removal_cv | -0.002055 | [-0.00242, -0.0017] | 100 % of parts |
| removal_out_of_band | -0.000548 | [-0.00127, +0] | 3 % of parts |
| removal_min | +0.006911 | [+0.00538, +0.00854] | 79 % of parts |
| removal_max | -0.01215 | [-0.0144, -0.00993] | 100 % of parts |

### Paired difference residual_sac_hybrid − approach_8 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac_hybrid − approach_8 (mean) | 95 % CI | residual_sac_hybrid better on |
|---|---|---|---|
| force_rmse | -0.01179 | [-0.0145, -0.00919] | 80 % of parts |
| force_mae | -0.001281 | [-0.00208, -0.000469] | 49 % of parts |
| in_band | -1.626e-06 | [-9.76e-06, +4.88e-06] | 2 % of parts |
| impact_peak | -1.772 | [-2.51, -1.1] | 86 % of parts |
| sweep_peak | +0.01476 | [+0.00257, +0.0277] | 28 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +0.2461 | [+0.232, +0.262] | 0 % of parts |
| cycle_time | +0.2461 | [+0.231, +0.261] | 0 % of parts |
| lateral_err_max_mm | +0.02833 | [+0.0243, +0.0321] | 3 % of parts |
| removal_cv | -0.00195 | [-0.00234, -0.00158] | 94 % of parts |
| removal_out_of_band | -0.0005058 | [-0.00114, +0] | 3 % of parts |
| removal_min | +0.007404 | [+0.00597, +0.00897] | 88 % of parts |
| removal_max | -0.01166 | [-0.014, -0.00935] | 91 % of parts |
