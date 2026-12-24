# RECAL v0.4.4 — validation results (Amendment B2)

Aggregate tables only; no patient-level data. Produced by `validation/analyse_v2.py` and `validation/analyse_selection.py` on runs made with RECAL 0.4.4 (code frozen at commit 2dccb7b). Log-loss differences: negative favours RECAL. Rows with fewer than three hospitals (E=100 on eICU-CRD) are listed but are not interpretable.

## eICU-CRD, XGBoost source models

### Primary endpoints (C1 vs frozen, C2 vs Platt; two-stage bootstrap)

| source              |   E |   runs |   hospitals |   dF_mean |   dF_lo |   dF_hi | C1_superior   |   harm_rate |   harm_lo |   harm_hi |   dP_mean |   dP_lo |   dP_hi | C2_noninferior   |
|:--------------------|----:|-------:|------------:|----------:|--------:|--------:|:--------------|------------:|----------:|----------:|----------:|--------:|--------:|:-----------------|
| S1_mimic            |  25 |    110 |          11 |   -0.0020 | -0.0058 |  0.0004 | False         |      0.0273 |    0.0000 |    0.0727 |    0.0051 |  0.0030 |  0.0072 | False            |
| S1_mimic            |  50 |    110 |          11 |   -0.0036 | -0.0082 | -0.0004 | True          |      0.0091 |    0.0000 |    0.0455 |    0.0042 |  0.0024 |  0.0058 | False            |
| S1_mimic            | 100 |     10 |           1 |    0.0000 |  0.0000 |  0.0000 | False         |      0.0000 |    0.0000 |    0.0000 |    0.0016 |  0.0016 |  0.0017 | True             |
| S2_leave_region_out |  25 |    110 |          11 |   -0.0008 | -0.0016 | -0.0001 | True          |      0.0000 |    0.0000 |    0.0000 |    0.0028 |  0.0011 |  0.0047 | False            |
| S2_leave_region_out |  50 |    110 |          11 |   -0.0010 | -0.0020 | -0.0001 | True          |      0.0000 |    0.0000 |    0.0000 |    0.0037 |  0.0020 |  0.0055 | False            |
| S2_leave_region_out | 100 |     10 |           1 |   -0.0090 | -0.0090 | -0.0090 | True          |      0.0000 |    0.0000 |    0.0000 |    0.0004 |  0.0004 |  0.0005 | True             |

### Nested estimate vs held-out truth (C3)

| source              |   E | metric   |   median_error_est_minus_holdout |   median_abs_error |   ci95_coverage |
|:--------------------|----:|:---------|---------------------------------:|-------------------:|----------------:|
| S1_mimic            |  25 | auroc    |                           0.0039 |             0.0251 |          0.9273 |
| S1_mimic            |  25 | brier    |                           0.0010 |             0.0037 |          0.9000 |
| S1_mimic            |  25 | slope    |                          -0.0300 |             0.1133 |          0.9091 |
| S1_mimic            |  25 | citl     |                          -0.0000 |             0.1082 |          0.8182 |
| S1_mimic            |  50 | auroc    |                          -0.0040 |             0.0195 |          0.9182 |
| S1_mimic            |  50 | brier    |                           0.0017 |             0.0032 |          0.8636 |
| S1_mimic            |  50 | slope    |                          -0.0220 |             0.0678 |          0.9000 |
| S1_mimic            |  50 | citl     |                           0.0309 |             0.1143 |          0.6636 |
| S1_mimic            | 100 | auroc    |                          -0.0065 |             0.0065 |          1.0000 |
| S1_mimic            | 100 | brier    |                           0.0035 |             0.0035 |          0.9000 |
| S1_mimic            | 100 | slope    |                          -0.0418 |             0.0418 |          1.0000 |
| S1_mimic            | 100 | citl     |                           0.0495 |             0.0495 |          1.0000 |
| S2_leave_region_out |  25 | auroc    |                           0.0006 |             0.0289 |          0.8273 |
| S2_leave_region_out |  25 | brier    |                           0.0010 |             0.0036 |          0.8273 |
| S2_leave_region_out |  25 | slope    |                          -0.0152 |             0.1332 |          0.8636 |
| S2_leave_region_out |  25 | citl     |                          -0.0041 |             0.0755 |          0.9091 |
| S2_leave_region_out |  50 | auroc    |                          -0.0013 |             0.0188 |          0.9182 |
| S2_leave_region_out |  50 | brier    |                           0.0019 |             0.0029 |          0.8727 |
| S2_leave_region_out |  50 | slope    |                          -0.0179 |             0.0900 |          0.9000 |
| S2_leave_region_out |  50 | citl     |                          -0.0004 |             0.0699 |          0.8636 |
| S2_leave_region_out | 100 | auroc    |                          -0.0148 |             0.0148 |          1.0000 |
| S2_leave_region_out | 100 | brier    |                           0.0068 |             0.0068 |          0.0000 |
| S2_leave_region_out | 100 | slope    |                          -0.0825 |             0.0825 |          1.0000 |
| S2_leave_region_out | 100 | citl     |                           0.2552 |             0.2552 |          0.2000 |

### Selection-rule ablation

| source              |   E | rule               |   harm_vs_frozen |   d_vs_frozen |   d_vs_platt | d_vs_platt_ci      |   d_vs_recal |   reproduces_stored_choice |
|:--------------------|----:|:-------------------|-----------------:|--------------:|-------------:|:-------------------|-------------:|---------------------------:|
| S1_mimic            |  25 | argmin             |           0.0727 |       -0.0042 |       0.0030 | [0.0008, 0.0066]   |      -0.0022 |                   nan      |
| S1_mimic            |  25 | parameter_order    |           0.0091 |       -0.0028 |       0.0043 | [0.0024, 0.0062]   |      -0.0008 |                   nan      |
| S1_mimic            |  25 | recal_actual       |           0.0273 |       -0.0020 |       0.0051 | [0.0030, 0.0070]   |       0.0000 |                     1.0000 |
| S1_mimic            |  25 | recalibration_only |           0.0000 |       -0.0030 |       0.0041 | [0.0022, 0.0060]   |      -0.0010 |                   nan      |
| S1_mimic            |  50 | argmin             |           0.0182 |       -0.0073 |       0.0004 | [0.0001, 0.0009]   |      -0.0037 |                   nan      |
| S1_mimic            |  50 | parameter_order    |           0.0000 |       -0.0037 |       0.0040 | [0.0025, 0.0055]   |      -0.0002 |                   nan      |
| S1_mimic            |  50 | recal_actual       |           0.0091 |       -0.0036 |       0.0042 | [0.0026, 0.0057]   |       0.0000 |                     1.0000 |
| S1_mimic            |  50 | recalibration_only |           0.0000 |       -0.0037 |       0.0040 | [0.0025, 0.0055]   |      -0.0002 |                   nan      |
| S1_mimic            | 100 | argmin             |           0.0000 |       -0.0017 |      -0.0001 | [-0.0001, -0.0001] |      -0.0017 |                   nan      |
| S1_mimic            | 100 | parameter_order    |           0.0000 |        0.0000 |       0.0016 | [0.0016, 0.0016]   |       0.0000 |                   nan      |
| S1_mimic            | 100 | recal_actual       |           0.0000 |        0.0000 |       0.0016 | [0.0016, 0.0016]   |       0.0000 |                     1.0000 |
| S1_mimic            | 100 | recalibration_only |           0.0000 |        0.0000 |       0.0016 | [0.0016, 0.0016]   |       0.0000 |                   nan      |
| S2_leave_region_out |  25 | argmin             |           0.0091 |       -0.0038 |      -0.0002 | [-0.0008, 0.0004]  |      -0.0030 |                   nan      |
| S2_leave_region_out |  25 | parameter_order    |           0.0000 |       -0.0008 |       0.0028 | [0.0011, 0.0045]   |       0.0000 |                   nan      |
| S2_leave_region_out |  25 | recal_actual       |           0.0000 |       -0.0008 |       0.0028 | [0.0011, 0.0045]   |       0.0000 |                     1.0000 |
| S2_leave_region_out |  25 | recalibration_only |           0.0000 |       -0.0006 |       0.0030 | [0.0012, 0.0049]   |       0.0002 |                   nan      |
| S2_leave_region_out |  50 | argmin             |           0.0000 |       -0.0044 |       0.0002 | [-0.0004, 0.0008]  |      -0.0035 |                   nan      |
| S2_leave_region_out |  50 | parameter_order    |           0.0000 |       -0.0010 |       0.0037 | [0.0020, 0.0054]   |       0.0000 |                   nan      |
| S2_leave_region_out |  50 | recal_actual       |           0.0000 |       -0.0010 |       0.0037 | [0.0020, 0.0054]   |       0.0000 |                     1.0000 |
| S2_leave_region_out |  50 | recalibration_only |           0.0000 |       -0.0008 |       0.0038 | [0.0021, 0.0057]   |       0.0001 |                   nan      |
| S2_leave_region_out | 100 | argmin             |           0.0000 |       -0.0090 |       0.0004 | [0.0004, 0.0004]   |       0.0000 |                   nan      |
| S2_leave_region_out | 100 | parameter_order    |           0.0000 |       -0.0090 |       0.0004 | [0.0004, 0.0004]   |       0.0000 |                   nan      |
| S2_leave_region_out | 100 | recal_actual       |           0.0000 |       -0.0090 |       0.0004 | [0.0004, 0.0004]   |       0.0000 |                     1.0000 |
| S2_leave_region_out | 100 | recalibration_only |           0.0000 |       -0.0090 |       0.0004 | [0.0004, 0.0004]   |       0.0000 |                   nan      |

### Stability of the choice across outer folds

| source              |   E |   mean |   median |   count |
|:--------------------|----:|-------:|---------:|--------:|
| S1_mimic            |  25 | 0.8164 |   0.9600 |     110 |
| S1_mimic            |  50 | 0.7655 |   0.9200 |     110 |
| S1_mimic            | 100 | 1.0000 |   1.0000 |      10 |
| S2_leave_region_out |  25 | 0.9025 |   1.0000 |     110 |
| S2_leave_region_out |  50 | 0.8927 |   1.0000 |     110 |
| S2_leave_region_out | 100 | 0.6600 |   0.6200 |      10 |

### Frequency of each chosen adaptation

| source              |   E | choice              |   share |
|:--------------------|----:|:--------------------|--------:|
| S1_mimic            |  25 | identity+none       |  0.7818 |
| S1_mimic            |  25 | identity+intercept  |  0.1636 |
| S1_mimic            |  25 | designed_drift+none |  0.0364 |
| S1_mimic            |  25 | designed+none       |  0.0182 |
| S1_mimic            |  50 | identity+none       |  0.6909 |
| S1_mimic            |  50 | identity+intercept  |  0.3000 |
| S1_mimic            |  50 | designed+none       |  0.0091 |
| S1_mimic            | 100 | identity+none       |  1.0000 |
| S2_leave_region_out |  25 | identity+none       |  0.9182 |
| S2_leave_region_out |  25 | identity+intercept  |  0.0636 |
| S2_leave_region_out |  25 | identity+logistic   |  0.0182 |
| S2_leave_region_out |  50 | identity+none       |  0.9000 |
| S2_leave_region_out |  50 | identity+intercept  |  0.0909 |
| S2_leave_region_out |  50 | identity+logistic   |  0.0091 |
| S2_leave_region_out | 100 | identity+intercept  |  1.0000 |

## eICU-CRD, MLP source models

### Primary endpoints (C1 vs frozen, C2 vs Platt; two-stage bootstrap)

| source              |   E |   runs |   hospitals |   dF_mean |   dF_lo |   dF_hi | C1_superior   |   harm_rate |   harm_lo |   harm_hi |   dP_mean |   dP_lo |   dP_hi | C2_noninferior   |
|:--------------------|----:|-------:|------------:|----------:|--------:|--------:|:--------------|------------:|----------:|----------:|----------:|--------:|--------:|:-----------------|
| S1_mimic            |  25 |    110 |          11 |   -0.0015 | -0.0032 | -0.0001 | True          |      0.0091 |    0.0000 |    0.0455 |    0.0058 |  0.0031 |  0.0084 | False            |
| S1_mimic            |  50 |    110 |          11 |   -0.0027 | -0.0057 | -0.0001 | True          |      0.0545 |    0.0000 |    0.1364 |    0.0057 |  0.0037 |  0.0081 | False            |
| S1_mimic            | 100 |     10 |           1 |    0.0008 |  0.0000 |  0.0025 | False         |      0.1000 |    0.0000 |    0.3000 |    0.0021 |  0.0011 |  0.0038 | False            |
| S2_leave_region_out |  25 |    110 |          11 |   -0.0018 | -0.0051 |  0.0005 | False         |      0.0273 |    0.0000 |    0.0909 |    0.0033 |  0.0012 |  0.0058 | False            |
| S2_leave_region_out |  50 |    110 |          11 |   -0.0032 | -0.0073 | -0.0001 | True          |      0.0182 |    0.0000 |    0.0727 |    0.0029 |  0.0017 |  0.0042 | False            |
| S2_leave_region_out | 100 |     10 |           1 |   -0.0012 | -0.0024 |  0.0000 | False         |      0.0000 |    0.0000 |    0.0000 |    0.0028 |  0.0017 |  0.0039 | False            |

### Nested estimate vs held-out truth (C3)

| source              |   E | metric   |   median_error_est_minus_holdout |   median_abs_error |   ci95_coverage |
|:--------------------|----:|:---------|---------------------------------:|-------------------:|----------------:|
| S1_mimic            |  25 | auroc    |                          -0.0011 |             0.0304 |          0.8909 |
| S1_mimic            |  25 | brier    |                           0.0003 |             0.0040 |          0.8364 |
| S1_mimic            |  25 | slope    |                           0.0058 |             0.1040 |          0.8455 |
| S1_mimic            |  25 | citl     |                           0.0395 |             0.1438 |          0.7545 |
| S1_mimic            |  50 | auroc    |                          -0.0209 |             0.0332 |          0.8455 |
| S1_mimic            |  50 | brier    |                           0.0008 |             0.0028 |          0.8364 |
| S1_mimic            |  50 | slope    |                          -0.0230 |             0.0871 |          0.8000 |
| S1_mimic            |  50 | citl     |                           0.0047 |             0.1473 |          0.6818 |
| S1_mimic            | 100 | auroc    |                          -0.0052 |             0.0068 |          1.0000 |
| S1_mimic            | 100 | brier    |                           0.0052 |             0.0052 |          0.6000 |
| S1_mimic            | 100 | slope    |                           0.0203 |             0.0203 |          1.0000 |
| S1_mimic            | 100 | citl     |                           0.1727 |             0.1794 |          0.0000 |
| S2_leave_region_out |  25 | auroc    |                          -0.0001 |             0.0305 |          0.9545 |
| S2_leave_region_out |  25 | brier    |                           0.0011 |             0.0031 |          0.8636 |
| S2_leave_region_out |  25 | slope    |                           0.0188 |             0.1247 |          0.9000 |
| S2_leave_region_out |  25 | citl     |                           0.0067 |             0.0916 |          0.8545 |
| S2_leave_region_out |  50 | auroc    |                          -0.0039 |             0.0203 |          0.9182 |
| S2_leave_region_out |  50 | brier    |                           0.0011 |             0.0029 |          0.7727 |
| S2_leave_region_out |  50 | slope    |                           0.0023 |             0.0953 |          0.8909 |
| S2_leave_region_out |  50 | citl     |                           0.0342 |             0.0546 |          0.8727 |
| S2_leave_region_out | 100 | auroc    |                          -0.0106 |             0.0106 |          1.0000 |
| S2_leave_region_out | 100 | brier    |                           0.0069 |             0.0069 |          0.1000 |
| S2_leave_region_out | 100 | slope    |                          -0.0655 |             0.0655 |          1.0000 |
| S2_leave_region_out | 100 | citl     |                           0.0240 |             0.0339 |          0.7000 |

### Selection-rule ablation

| source              |   E | rule               |   harm_vs_frozen |   d_vs_frozen |   d_vs_platt | d_vs_platt_ci     |   d_vs_recal |   reproduces_stored_choice |
|:--------------------|----:|:-------------------|-----------------:|--------------:|-------------:|:------------------|-------------:|---------------------------:|
| S1_mimic            |  25 | argmin             |           0.1000 |       -0.0045 |       0.0028 | [0.0011, 0.0046]  |      -0.0030 |                   nan      |
| S1_mimic            |  25 | parameter_order    |           0.0000 |       -0.0028 |       0.0044 | [0.0024, 0.0066]  |      -0.0013 |                   nan      |
| S1_mimic            |  25 | recal_actual       |           0.0091 |       -0.0015 |       0.0058 | [0.0032, 0.0084]  |       0.0000 |                     1.0000 |
| S1_mimic            |  25 | recalibration_only |           0.0000 |       -0.0028 |       0.0045 | [0.0024, 0.0068]  |      -0.0013 |                   nan      |
| S1_mimic            |  50 | argmin             |           0.0727 |       -0.0055 |       0.0029 | [0.0006, 0.0055]  |      -0.0028 |                   nan      |
| S1_mimic            |  50 | parameter_order    |           0.0273 |       -0.0046 |       0.0038 | [0.0025, 0.0050]  |      -0.0019 |                   nan      |
| S1_mimic            |  50 | recal_actual       |           0.0545 |       -0.0027 |       0.0057 | [0.0039, 0.0077]  |       0.0000 |                     1.0000 |
| S1_mimic            |  50 | recalibration_only |           0.0000 |       -0.0049 |       0.0034 | [0.0021, 0.0048]  |      -0.0023 |                   nan      |
| S1_mimic            | 100 | argmin             |           1.0000 |        0.0066 |       0.0078 | [0.0078, 0.0078]  |       0.0057 |                   nan      |
| S1_mimic            | 100 | parameter_order    |           0.1000 |        0.0005 |       0.0018 | [0.0018, 0.0018]  |      -0.0003 |                   nan      |
| S1_mimic            | 100 | recal_actual       |           0.1000 |        0.0008 |       0.0021 | [0.0021, 0.0021]  |       0.0000 |                     1.0000 |
| S1_mimic            | 100 | recalibration_only |           0.0000 |        0.0000 |       0.0012 | [0.0012, 0.0012]  |      -0.0008 |                   nan      |
| S2_leave_region_out |  25 | argmin             |           0.0364 |       -0.0043 |       0.0009 | [-0.0003, 0.0022] |      -0.0024 |                   nan      |
| S2_leave_region_out |  25 | parameter_order    |           0.0000 |       -0.0026 |       0.0025 | [0.0005, 0.0047]  |      -0.0008 |                   nan      |
| S2_leave_region_out |  25 | recal_actual       |           0.0273 |       -0.0018 |       0.0033 | [0.0012, 0.0057]  |       0.0000 |                     1.0000 |
| S2_leave_region_out |  25 | recalibration_only |           0.0000 |       -0.0024 |       0.0028 | [0.0009, 0.0049]  |      -0.0005 |                   nan      |
| S2_leave_region_out |  50 | argmin             |           0.0091 |       -0.0055 |       0.0007 | [0.0001, 0.0016]  |      -0.0022 |                   nan      |
| S2_leave_region_out |  50 | parameter_order    |           0.0091 |       -0.0035 |       0.0027 | [0.0015, 0.0039]  |      -0.0002 |                   nan      |
| S2_leave_region_out |  50 | recal_actual       |           0.0182 |       -0.0032 |       0.0029 | [0.0018, 0.0042]  |       0.0000 |                     1.0000 |
| S2_leave_region_out |  50 | recalibration_only |           0.0000 |       -0.0034 |       0.0027 | [0.0015, 0.0040]  |      -0.0002 |                   nan      |
| S2_leave_region_out | 100 | argmin             |           0.0000 |       -0.0039 |       0.0001 | [0.0001, 0.0001]  |      -0.0027 |                   nan      |
| S2_leave_region_out | 100 | parameter_order    |           0.0000 |       -0.0012 |       0.0028 | [0.0028, 0.0028]  |       0.0000 |                   nan      |
| S2_leave_region_out | 100 | recal_actual       |           0.0000 |       -0.0012 |       0.0028 | [0.0028, 0.0028]  |       0.0000 |                     1.0000 |
| S2_leave_region_out | 100 | recalibration_only |           0.0000 |       -0.0012 |       0.0028 | [0.0028, 0.0028]  |       0.0000 |                   nan      |

### Stability of the choice across outer folds

| source              |   E |   mean |   median |   count |
|:--------------------|----:|-------:|---------:|--------:|
| S1_mimic            |  25 | 0.7451 |   0.8800 |     110 |
| S1_mimic            |  50 | 0.6040 |   0.6800 |     110 |
| S1_mimic            | 100 | 0.7360 |   0.8000 |      10 |
| S2_leave_region_out |  25 | 0.8138 |   0.9600 |     110 |
| S2_leave_region_out |  50 | 0.7989 |   0.9600 |     110 |
| S2_leave_region_out | 100 | 0.6200 |   0.8600 |      10 |

### Frequency of each chosen adaptation

| source              |   E | choice                   |   share |
|:--------------------|----:|:-------------------------|--------:|
| S1_mimic            |  25 | identity+none            |  0.7273 |
| S1_mimic            |  25 | identity+intercept       |  0.1182 |
| S1_mimic            |  25 | designed+none            |  0.0909 |
| S1_mimic            |  25 | designed_drift+none      |  0.0455 |
| S1_mimic            |  25 | identity+logistic        |  0.0182 |
| S1_mimic            |  50 | identity+none            |  0.5273 |
| S1_mimic            |  50 | identity+intercept       |  0.1364 |
| S1_mimic            |  50 | designed+none            |  0.1182 |
| S1_mimic            |  50 | designed_drift+none      |  0.1000 |
| S1_mimic            |  50 | identity+logistic        |  0.0727 |
| S1_mimic            |  50 | designed+intercept       |  0.0364 |
| S1_mimic            |  50 | designed_drift+intercept |  0.0091 |
| S1_mimic            | 100 | identity+none            |  0.9000 |
| S1_mimic            | 100 | designed_drift+none      |  0.1000 |
| S2_leave_region_out |  25 | identity+none            |  0.7909 |
| S2_leave_region_out |  25 | identity+intercept       |  0.1455 |
| S2_leave_region_out |  25 | designed+none            |  0.0273 |
| S2_leave_region_out |  25 | designed+intercept       |  0.0182 |
| S2_leave_region_out |  25 | designed_drift+none      |  0.0091 |
| S2_leave_region_out |  25 | identity+logistic        |  0.0091 |
| S2_leave_region_out |  50 | identity+none            |  0.7091 |
| S2_leave_region_out |  50 | identity+intercept       |  0.2000 |
| S2_leave_region_out |  50 | identity+logistic        |  0.0364 |
| S2_leave_region_out |  50 | designed+intercept       |  0.0273 |
| S2_leave_region_out |  50 | designed+none            |  0.0182 |
| S2_leave_region_out |  50 | designed_drift+intercept |  0.0091 |
| S2_leave_region_out | 100 | identity+none            |  0.7000 |
| S2_leave_region_out | 100 | identity+intercept       |  0.3000 |

## Development transfers (INSPIRE, MIMIC-IV, NWICU)

### Primary endpoints (C1 vs frozen, C2 vs Platt; two-stage bootstrap)

| source   |   E |   runs |   hospitals |   dF_mean |   dF_lo |   dF_hi | C1_superior   |   harm_rate |   harm_lo |   harm_hi |   dP_mean |   dP_lo |   dP_hi | C2_noninferior   |
|:---------|----:|-------:|------------:|----------:|--------:|--------:|:--------------|------------:|----------:|----------:|----------:|--------:|--------:|:-----------------|
| control  |  25 |     10 |           1 |    0.0000 |  0.0000 |  0.0000 | False         |      0.0000 |    0.0000 |    0.0000 |   -0.0014 | -0.0028 | -0.0004 | True             |
| control  |  50 |     10 |           1 |    0.0000 |  0.0000 |  0.0000 | False         |      0.0000 |    0.0000 |    0.0000 |   -0.0008 | -0.0013 | -0.0003 | True             |
| control  | 100 |     10 |           1 |    0.0000 |  0.0000 |  0.0000 | False         |      0.0000 |    0.0000 |    0.0000 |   -0.0003 | -0.0008 | -0.0000 | True             |
| real     |  25 |     60 |           6 |   -0.0206 | -0.0416 | -0.0047 | True          |      0.0000 |    0.0000 |    0.0000 |    0.0042 |  0.0001 |  0.0090 | False            |
| real     |  50 |     60 |           6 |   -0.0229 | -0.0446 | -0.0075 | True          |      0.0000 |    0.0000 |    0.0000 |    0.0027 | -0.0004 |  0.0069 | False            |
| real     | 100 |     40 |           4 |   -0.0267 | -0.0628 | -0.0022 | True          |      0.0000 |    0.0000 |    0.0000 |    0.0017 |  0.0006 |  0.0030 | False            |

### Nested estimate vs held-out truth (C3)

| source   |   E | metric   |   median_error_est_minus_holdout |   median_abs_error |   ci95_coverage |
|:---------|----:|:---------|---------------------------------:|-------------------:|----------------:|
| control  |  25 | auroc    |                          -0.0007 |             0.0176 |          0.9000 |
| control  |  25 | brier    |                           0.0012 |             0.0048 |          0.9000 |
| control  |  25 | slope    |                          -0.0270 |             0.1190 |          1.0000 |
| control  |  25 | citl     |                           0.0158 |             0.0573 |          1.0000 |
| control  |  50 | auroc    |                          -0.0022 |             0.0165 |          1.0000 |
| control  |  50 | brier    |                          -0.0005 |             0.0014 |          1.0000 |
| control  |  50 | slope    |                           0.0351 |             0.0894 |          0.9000 |
| control  |  50 | citl     |                           0.0092 |             0.0444 |          1.0000 |
| control  | 100 | auroc    |                           0.0048 |             0.0150 |          1.0000 |
| control  | 100 | brier    |                           0.0006 |             0.0019 |          1.0000 |
| control  | 100 | slope    |                           0.0182 |             0.0650 |          0.9000 |
| control  | 100 | citl     |                          -0.0002 |             0.0446 |          0.9000 |
| real     |  25 | auroc    |                           0.0057 |             0.0368 |          0.8667 |
| real     |  25 | brier    |                          -0.0003 |             0.0017 |          0.7833 |
| real     |  25 | slope    |                          -0.0026 |             0.2216 |          0.7333 |
| real     |  25 | citl     |                           0.0085 |             0.0674 |          0.8333 |
| real     |  50 | auroc    |                           0.0030 |             0.0348 |          0.7000 |
| real     |  50 | brier    |                           0.0004 |             0.0016 |          0.6667 |
| real     |  50 | slope    |                          -0.0596 |             0.2017 |          0.6500 |
| real     |  50 | citl     |                           0.0098 |             0.0371 |          0.9000 |
| real     | 100 | auroc    |                           0.0025 |             0.0154 |          1.0000 |
| real     | 100 | brier    |                          -0.0006 |             0.0014 |          0.9000 |
| real     | 100 | slope    |                          -0.0071 |             0.0790 |          0.8750 |
| real     | 100 | citl     |                          -0.0003 |             0.0483 |          0.7250 |

### Selection-rule ablation

| source   |   E | rule               |   harm_vs_frozen |   d_vs_frozen |   d_vs_platt | d_vs_platt_ci      |   d_vs_recal |   reproduces_stored_choice |
|:---------|----:|:-------------------|-----------------:|--------------:|-------------:|:-------------------|-------------:|---------------------------:|
| control  |  25 | argmin             |           0.1000 |        0.0011 |      -0.0003 | [-0.0003, -0.0003] |       0.0011 |                   nan      |
| control  |  25 | parameter_order    |           0.0000 |        0.0000 |      -0.0014 | [-0.0014, -0.0014] |       0.0000 |                   nan      |
| control  |  25 | recal_actual       |           0.0000 |        0.0000 |      -0.0014 | [-0.0014, -0.0014] |       0.0000 |                     1.0000 |
| control  |  25 | recalibration_only |           0.0000 |        0.0000 |      -0.0014 | [-0.0014, -0.0014] |       0.0000 |                   nan      |
| control  |  50 | argmin             |           0.0000 |        0.0007 |      -0.0001 | [-0.0001, -0.0001] |       0.0007 |                   nan      |
| control  |  50 | parameter_order    |           0.0000 |        0.0000 |      -0.0008 | [-0.0008, -0.0008] |       0.0000 |                   nan      |
| control  |  50 | recal_actual       |           0.0000 |        0.0000 |      -0.0008 | [-0.0008, -0.0008] |       0.0000 |                     1.0000 |
| control  |  50 | recalibration_only |           0.0000 |        0.0000 |      -0.0008 | [-0.0008, -0.0008] |       0.0000 |                   nan      |
| control  | 100 | argmin             |           0.0000 |        0.0002 |      -0.0002 | [-0.0002, -0.0002] |       0.0002 |                   nan      |
| control  | 100 | parameter_order    |           0.0000 |        0.0000 |      -0.0003 | [-0.0003, -0.0003] |       0.0000 |                   nan      |
| control  | 100 | recal_actual       |           0.0000 |        0.0000 |      -0.0003 | [-0.0003, -0.0003] |       0.0000 |                     1.0000 |
| control  | 100 | recalibration_only |           0.0000 |        0.0000 |      -0.0003 | [-0.0003, -0.0003] |       0.0000 |                   nan      |
| real     |  25 | argmin             |           0.0167 |       -0.0229 |       0.0019 | [0.0000, 0.0043]   |      -0.0023 |                   nan      |
| real     |  25 | parameter_order    |           0.0000 |       -0.0212 |       0.0037 | [0.0004, 0.0073]   |      -0.0006 |                   nan      |
| real     |  25 | recal_actual       |           0.0000 |       -0.0206 |       0.0042 | [0.0005, 0.0082]   |       0.0000 |                     1.0000 |
| real     |  25 | recalibration_only |           0.0000 |       -0.0212 |       0.0036 | [0.0006, 0.0072]   |      -0.0006 |                   nan      |
| real     |  50 | argmin             |           0.0000 |       -0.0242 |       0.0014 | [-0.0009, 0.0045]  |      -0.0013 |                   nan      |
| real     |  50 | parameter_order    |           0.0000 |       -0.0242 |       0.0013 | [-0.0005, 0.0035]  |      -0.0014 |                   nan      |
| real     |  50 | recal_actual       |           0.0000 |       -0.0229 |       0.0027 | [-0.0004, 0.0063]  |       0.0000 |                     1.0000 |
| real     |  50 | recalibration_only |           0.0000 |       -0.0241 |       0.0015 | [-0.0002, 0.0037]  |      -0.0012 |                   nan      |
| real     | 100 | argmin             |           0.0000 |       -0.0273 |       0.0011 | [-0.0000, 0.0027]  |      -0.0006 |                   nan      |
| real     | 100 | parameter_order    |           0.0000 |       -0.0267 |       0.0017 | [0.0010, 0.0026]   |       0.0000 |                   nan      |
| real     | 100 | recal_actual       |           0.0000 |       -0.0267 |       0.0017 | [0.0010, 0.0026]   |       0.0000 |                     1.0000 |
| real     | 100 | recalibration_only |           0.0000 |       -0.0269 |       0.0015 | [0.0004, 0.0026]   |      -0.0002 |                   nan      |

### Stability of the choice across outer folds

| source   |   E |   mean |   median |   count |
|:---------|----:|-------:|---------:|--------:|
| control  |  25 | 0.9880 |   1.0000 |      10 |
| control  |  50 | 1.0000 |   1.0000 |      10 |
| control  | 100 | 1.0000 |   1.0000 |      10 |
| real     |  25 | 0.7233 |   0.8200 |      60 |
| real     |  50 | 0.7533 |   0.8200 |      60 |
| real     | 100 | 0.7520 |   0.8400 |      40 |

### Frequency of each chosen adaptation

| source   |   E | choice                   |   share |
|:---------|----:|:-------------------------|--------:|
| control  |  25 | identity+none            |  1.0000 |
| control  |  50 | identity+none            |  1.0000 |
| control  | 100 | identity+none            |  1.0000 |
| real     |  25 | identity+intercept       |  0.4000 |
| real     |  25 | identity+none            |  0.3667 |
| real     |  25 | identity+logistic        |  0.1000 |
| real     |  25 | designed+intercept       |  0.0833 |
| real     |  25 | designed+logistic        |  0.0333 |
| real     |  25 | designed_drift+logistic  |  0.0167 |
| real     |  50 | identity+intercept       |  0.3167 |
| real     |  50 | identity+none            |  0.3000 |
| real     |  50 | identity+logistic        |  0.2333 |
| real     |  50 | designed+intercept       |  0.1000 |
| real     |  50 | designed+logistic        |  0.0333 |
| real     |  50 | designed_drift+intercept |  0.0167 |
| real     | 100 | identity+logistic        |  0.4250 |
| real     | 100 | identity+none            |  0.3250 |
| real     | 100 | identity+intercept       |  0.1750 |
| real     | 100 | designed+logistic        |  0.0750 |

## eICU-CRD, permuted-label control (XGBoost; S1, E=50; 11 hospitals × 10 replicates)

Cohort labels permuted before adaptation (seed key 9); held-out data untouched. Preregistered criterion (B2): median nested AUROC estimate in [0.45, 0.55] and 95% CI containing 0.5 in at least 90% of runs.

| runs | median AUROC estimate | IQR | CI contains 0.5 | criterion met |
|---:|---:|:---|---:|:---|
| 110 | 0.492 | [0.468, 0.533] | 0.945 | yes |

Chosen adaptations: identity+logistic 67, designed+logistic 23, designed_drift+logistic 19, designed_drift+isotonic 1.

