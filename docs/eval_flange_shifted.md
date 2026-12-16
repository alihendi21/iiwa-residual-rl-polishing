Evaluation (flange_shifted conditions, 100 episodes, test seeds 100000..100099); mean ± 95% CI

| metric | baseline | approach_4 | approach_8 | residual_sac | residual_sac_hybrid |
|---|---|---|---|---|---|
| force_rmse | 0.188 ± 0.0058 | 0.187 ± 0.0058 | 0.189 ± 0.0057 | 0.152 ± 0.0046 | 0.154 ± 0.0049 |
| force_mae | 0.0737 ± 0.0018 | 0.0736 ± 0.0018 | 0.0742 ± 0.0018 | 0.0665 ± 0.0019 | 0.0666 ± 0.0019 |
| in_band | 0.999 ± 4.5e-05 | 0.999 ± 4.5e-05 | 0.999 ± 4.6e-05 | 0.999 ± 3.4e-05 | 0.999 ± 3.5e-05 |
| impact_peak | 10.4 ± 0.0092 | 10.6 ± 0.1 | 25.7 ± 1.8 | 10.3 ± 0.01 | 10.5 ± 0.11 |
| sweep_peak | 15.2 ± 0.26 | 15.1 ± 0.27 | 15.2 ± 0.26 | 15.1 ± 0.24 | 15.1 ± 0.25 |
| contact_loss_ms | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| approach_time | 1.01 ± 0.044 | 0.504 ± 0.023 | 0.195 ± 0.017 | 1.69 ± 0.074 | 0.504 ± 0.023 |
| cycle_time | 7.96 ± 0.044 | 7.45 ± 0.023 | 7.15 ± 0.017 | 8.64 ± 0.074 | 7.45 ± 0.023 |
| lateral_err_max_mm | 0.375 ± 0.016 | 0.383 ± 0.015 | 0.33 ± 0.016 | 0.372 ± 0.016 | 0.383 ± 0.015 |
| removal_cv | 0.0426 ± 0.002 | 0.0426 ± 0.002 | 0.0426 ± 0.002 | 0.0363 ± 0.0018 | 0.0365 ± 0.0018 |
| removal_out_of_band | 0.0117 ± 0.0034 | 0.0116 ± 0.0034 | 0.0118 ± 0.0033 | 0.00381 ± 0.0018 | 0.00389 ± 0.0018 |
| removal_min | 0.816 ± 0.0076 | 0.816 ± 0.0076 | 0.815 ± 0.0076 | 0.838 ± 0.0073 | 0.837 ± 0.0072 |
| removal_max | 1.19 ± 0.0088 | 1.19 ± 0.0088 | 1.19 ± 0.0088 | 1.15 ± 0.0076 | 1.15 ± 0.0077 |
| completed | 1 | 1 | 1 | 1 | 1 |

### Paired difference residual_sac − baseline (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac − baseline (mean) | 95 % CI | residual_sac better on |
|---|---|---|---|
| force_rmse | -0.03527 | [-0.0373, -0.0333] | 100 % of parts |
| force_mae | -0.007247 | [-0.00825, -0.00621] | 90 % of parts |
| in_band | +5.528e-05 | [+3.41e-05, +7.8e-05] | 30 % of parts |
| impact_peak | -0.08484 | [-0.0979, -0.0718] | 91 % of parts |
| sweep_peak | -0.1097 | [-0.175, -0.0496] | 64 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +0.6708 | [+0.639, +0.704] | 0 % of parts |
| cycle_time | +0.6708 | [+0.639, +0.704] | 0 % of parts |
| lateral_err_max_mm | -0.002402 | [-0.00282, -0.00197] | 88 % of parts |
| removal_cv | -0.00636 | [-0.00673, -0.00601] | 100 % of parts |
| removal_out_of_band | -0.00793 | [-0.0103, -0.00571] | 38 % of parts |
| removal_min | +0.02184 | [+0.0202, +0.0236] | 100 % of parts |
| removal_max | -0.03976 | [-0.042, -0.0376] | 100 % of parts |

### Paired difference residual_sac − approach_4 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac − approach_4 (mean) | 95 % CI | residual_sac better on |
|---|---|---|---|
| force_rmse | -0.03484 | [-0.0369, -0.0328] | 100 % of parts |
| force_mae | -0.007129 | [-0.00817, -0.00604] | 91 % of parts |
| in_band | +4.228e-05 | [+2.11e-05, +6.34e-05] | 28 % of parts |
| impact_peak | -0.2529 | [-0.37, -0.162] | 91 % of parts |
| sweep_peak | -0.08699 | [-0.165, -0.0152] | 60 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +1.181 | [+1.13, +1.23] | 0 % of parts |
| cycle_time | +1.181 | [+1.13, +1.23] | 0 % of parts |
| lateral_err_max_mm | -0.01055 | [-0.0125, -0.00855] | 84 % of parts |
| removal_cv | -0.006283 | [-0.00664, -0.00593] | 100 % of parts |
| removal_out_of_band | -0.007804 | [-0.0101, -0.00566] | 41 % of parts |
| removal_min | +0.02221 | [+0.0206, +0.0239] | 100 % of parts |
| removal_max | -0.03897 | [-0.0411, -0.0369] | 100 % of parts |

### Paired difference residual_sac − approach_8 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac − approach_8 (mean) | 95 % CI | residual_sac better on |
|---|---|---|---|
| force_rmse | -0.03611 | [-0.0381, -0.0341] | 100 % of parts |
| force_mae | -0.007767 | [-0.00891, -0.0066] | 92 % of parts |
| in_band | +4.878e-05 | [+2.6e-05, +7.32e-05] | 27 % of parts |
| impact_peak | -15.39 | [-17.2, -13.7] | 100 % of parts |
| sweep_peak | -0.09397 | [-0.176, -0.014] | 60 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +1.49 | [+1.42, +1.56] | 0 % of parts |
| cycle_time | +1.49 | [+1.42, +1.56] | 0 % of parts |
| lateral_err_max_mm | +0.04277 | [+0.0395, +0.046] | 3 % of parts |
| removal_cv | -0.006367 | [-0.00674, -0.006] | 100 % of parts |
| removal_out_of_band | -0.007977 | [-0.0103, -0.00578] | 40 % of parts |
| removal_min | +0.02236 | [+0.0206, +0.0242] | 100 % of parts |
| removal_max | -0.03939 | [-0.0416, -0.0373] | 100 % of parts |

### Paired difference residual_sac_hybrid − baseline (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac_hybrid − baseline (mean) | 95 % CI | residual_sac_hybrid better on |
|---|---|---|---|
| force_rmse | -0.03422 | [-0.036, -0.0324] | 100 % of parts |
| force_mae | -0.007095 | [-0.00807, -0.00604] | 91 % of parts |
| in_band | +5.854e-05 | [+3.9e-05, +7.8e-05] | 34 % of parts |
| impact_peak | +0.1054 | [+0.0115, +0.226] | 76 % of parts |
| sweep_peak | -0.0761 | [-0.143, -0.0123] | 57 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | -0.5102 | [-0.532, -0.49] | 100 % of parts |
| cycle_time | -0.5103 | [-0.531, -0.489] | 100 % of parts |
| lateral_err_max_mm | +0.0079 | [+0.00572, +0.00993] | 18 % of parts |
| removal_cv | -0.006173 | [-0.00654, -0.00581] | 100 % of parts |
| removal_out_of_band | -0.007846 | [-0.0102, -0.00563] | 38 % of parts |
| removal_min | +0.02114 | [+0.0195, +0.0228] | 100 % of parts |
| removal_max | -0.03896 | [-0.0411, -0.0369] | 100 % of parts |

### Paired difference residual_sac_hybrid − approach_4 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac_hybrid − approach_4 (mean) | 95 % CI | residual_sac_hybrid better on |
|---|---|---|---|
| force_rmse | -0.03379 | [-0.0355, -0.032] | 100 % of parts |
| force_mae | -0.006978 | [-0.00788, -0.00605] | 91 % of parts |
| in_band | +4.553e-05 | [+2.93e-05, +6.18e-05] | 28 % of parts |
| impact_peak | -0.06264 | [-0.0717, -0.0539] | 79 % of parts |
| sweep_peak | -0.05342 | [-0.126, +0.0132] | 49 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +0 | [+0, +0] | 0 % of parts |
| cycle_time | +0 | [+0, +0] | 0 % of parts |
| lateral_err_max_mm | -0.0002457 | [-0.000345, -0.000155] | 68 % of parts |
| removal_cv | -0.006096 | [-0.00643, -0.00576] | 100 % of parts |
| removal_out_of_band | -0.00772 | [-0.0101, -0.00557] | 41 % of parts |
| removal_min | +0.02151 | [+0.02, +0.0231] | 99 % of parts |
| removal_max | -0.03818 | [-0.04, -0.0364] | 100 % of parts |

### Paired difference residual_sac_hybrid − approach_8 (same 100 parts, bootstrap 95 % CI)

| metric | residual_sac_hybrid − approach_8 (mean) | 95 % CI | residual_sac_hybrid better on |
|---|---|---|---|
| force_rmse | -0.03506 | [-0.0369, -0.0332] | 100 % of parts |
| force_mae | -0.007616 | [-0.00879, -0.00644] | 90 % of parts |
| in_band | +5.203e-05 | [+3.25e-05, +7.15e-05] | 30 % of parts |
| impact_peak | -15.2 | [-17, -13.5] | 100 % of parts |
| sweep_peak | -0.0604 | [-0.127, +0.00778] | 58 % of parts |
| contact_loss_ms | +0 | [+0, +0] | 0 % of parts |
| approach_time | +0.3091 | [+0.284, +0.336] | 0 % of parts |
| cycle_time | +0.3091 | [+0.283, +0.335] | 0 % of parts |
| lateral_err_max_mm | +0.05308 | [+0.0495, +0.0566] | 3 % of parts |
| removal_cv | -0.00618 | [-0.00655, -0.0058] | 100 % of parts |
| removal_out_of_band | -0.007893 | [-0.0103, -0.0057] | 40 % of parts |
| removal_min | +0.02167 | [+0.02, +0.0234] | 99 % of parts |
| removal_max | -0.0386 | [-0.0407, -0.0366] | 100 % of parts |
