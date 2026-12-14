# Inferred-patient sensitivity analysis of cross-study CIs

_Generated 2026-12-08 17:30 by `src/cluster_report.py`._

Patient IDs are not available (Tataru & David's per-sample files are offline), so samples were grouped into patient-like clusters by taxa similarity (`src/infer_clusters.py`) and the bootstrap resampled clusters (`src/cluster_recheck.py`). These are inferred clusters, not patient IDs. Levels:

| Cohort | Level | Clusters | Control clusters | Largest |
|---|---|---|---|---|
| hv | calibrated | 118 | 6 | 24 |
| hv | coarse70 | 101 | 5 | 53 |
| hv | matched | 118 | 9 | 29 |
| hmp2 | calibrated | 81 | 17 | 12 |
| hmp2 | coarse70 | 75 | 16 | 14 |
| hmp2 | matched | 81 | 17 | 12 |

`matched`: Halfvarson cut to its published 9 controls and 109 IBD patients (Halfvarson et al. 2017); HMP2 at the similarity threshold that gives Halfvarson 118. `calibrated`: one threshold giving Halfvarson 118 in total (only 6 control clusters, so wider). `coarse70`: a looser threshold, fewer clusters.

- `matched`: 95 of 216 sample-level CIs excluded the null; 58 still do. Median CI width ×1.50 (HMP2 ×1.33, Halfvarson ×1.70).
- `calibrated`: 95 of 216 sample-level CIs excluded the null; 26 still do. Median CI width ×1.54 (HMP2 ×1.33, Halfvarson ×2.20).
- `coarse70`: 95 of 216 sample-level CIs excluded the null; 24 still do. Median CI width ×1.66 (HMP2 ×1.34, Halfvarson ×2.48).

## Comparisons whose published CI excluded the null (and the reproduction)

Null = 0 for Δ, 0.5 for AUROC.

| Section | Comparison | Cohort | Estimate [sample CI] | Clustered CI (matched) | matched | calibrated | coarse70 |
|---|---|---|---|---|---|---|---|
| repro | Pope's ensemble (sorted) | HMP2 | +0.686 [+0.582, +0.774] | [+0.494, +0.829] | incl. | incl. | incl. |
| repro | Pope's ensemble (sorted) | Halfvarson | +0.830 [+0.769, +0.886] | [+0.698, +0.926] | excl. ↑ | excl. ↑ | incl. |
| phase0 | clr − ra (RF balanced) | HMP2 | -0.218 [-0.314, -0.114] | [-0.314, -0.080] | excl. ↓ | excl. ↓ | excl. ↓ |
| phase0 | clr − ra (RF balanced) | Halfvarson | -0.206 [-0.300, -0.110] | [-0.382, -0.010] | excl. ↓ | incl. | incl. |
| phase0 | clr − ra (RF unweighted) | HMP2 | +0.066 [+0.004, +0.123] | [-0.018, +0.141] | incl. | incl. | incl. |
| phase0 | clr − ra (RF unweighted) | Halfvarson | +0.092 [+0.065, +0.122] | [+0.050, +0.140] | excl. ↑ | excl. ↑ | excl. ↑ |
| e4 | shuffle − sorted | HMP2 | +0.020 [+0.009, +0.033] | [+0.005, +0.040] | excl. ↑ | excl. ↑ | excl. ↑ |
| e4 | reverse − sorted | HMP2 | +0.039 [+0.019, +0.062] | [+0.012, +0.073] | excl. ↑ | excl. ↑ | excl. ↑ |
| e4 | top32 − sorted | HMP2 | +0.088 [+0.018, +0.169] | [-0.021, +0.219] | incl. | incl. | incl. |
| e4 | top64 − sorted | HMP2 | +0.094 [+0.041, +0.157] | [+0.008, +0.200] | excl. ↑ | excl. ↑ | excl. ↑ |
| e4 | top128 − sorted | HMP2 | +0.027 [+0.003, +0.055] | [-0.010, +0.060] | incl. | incl. | incl. |
| e4 | top256 − sorted | HMP2 | -0.002 [-0.006, -0.000] | [-0.006, -0.000] | excl. ↓ | excl. ↓ | excl. ↓ |
| e4 | rand16 − top16 | HMP2 | -0.157 [-0.270, -0.054] | [-0.279, +0.027] | incl. | incl. | incl. |
| e4 | rand32 − sorted | HMP2 | -0.095 [-0.181, -0.014] | [-0.208, +0.056] | incl. | incl. | incl. |
| e4 | rand32 − top32 | HMP2 | -0.183 [-0.281, -0.094] | [-0.299, -0.021] | excl. ↓ | excl. ↓ | excl. ↓ |
| e4 | rand64 − sorted | HMP2 | -0.110 [-0.199, -0.024] | [-0.235, +0.055] | incl. | incl. | incl. |
| e4 | rand64 − top64 | HMP2 | -0.204 [-0.306, -0.106] | [-0.335, -0.023] | excl. ↓ | excl. ↓ | excl. ↓ |
| e4 | rand128 − top128 | HMP2 | -0.066 [-0.133, -0.005] | [-0.158, +0.050] | incl. | incl. | incl. |
| e4 | top16 − sorted | Halfvarson | -0.217 [-0.296, -0.132] | [-0.358, -0.079] | excl. ↓ | excl. ↓ | incl. |
| e4 | top32 − sorted | Halfvarson | -0.208 [-0.283, -0.134] | [-0.314, -0.102] | excl. ↓ | excl. ↓ | incl. |
| e4 | top64 − sorted | Halfvarson | -0.140 [-0.203, -0.080] | [-0.247, -0.038] | excl. ↓ | incl. | incl. |
| e4 | top128 − sorted | Halfvarson | -0.045 [-0.091, -0.001] | [-0.126, +0.032] | incl. | incl. | incl. |
| e4 | rand16 − sorted | Halfvarson | -0.265 [-0.324, -0.203] | [-0.364, -0.140] | excl. ↓ | excl. ↓ | incl. |
| e4 | rand32 − sorted | Halfvarson | -0.211 [-0.261, -0.155] | [-0.288, -0.115] | excl. ↓ | excl. ↓ | incl. |
| e4 | rand64 − sorted | Halfvarson | -0.134 [-0.181, -0.080] | [-0.207, -0.047] | excl. ↓ | incl. | incl. |
| e4 | rand128 − sorted | Halfvarson | -0.101 [-0.145, -0.055] | [-0.162, -0.030] | excl. ↓ | incl. | incl. |
| e4 | rand128 − top128 | Halfvarson | -0.056 [-0.105, -0.007] | [-0.133, +0.018] | incl. | incl. | incl. |
| e5b | pope ensemble, epoch 1 | HMP2 | +0.653 [+0.550, +0.746] | [+0.456, +0.795] | incl. | incl. | incl. |
| e5b | pope epoch 5 − epoch 1 | HMP2 | -0.076 [-0.116, -0.033] | [-0.143, -0.003] | excl. ↓ | excl. ↓ | excl. ↓ |
| e5b | pope epoch 10 − epoch 1 | HMP2 | -0.123 [-0.188, -0.060] | [-0.224, -0.007] | excl. ↓ | excl. ↓ | excl. ↓ |
| e5b | pope epoch 20 − epoch 1 | HMP2 | -0.141 [-0.230, -0.045] | [-0.265, +0.019] | incl. | incl. | incl. |
| e5b | pope epoch 50 − epoch 1 | HMP2 | -0.180 [-0.288, -0.073] | [-0.323, -0.007] | excl. ↓ | excl. ↓ | excl. ↓ |
| e5b | pope ensemble, epoch 1 | Halfvarson | +0.808 [+0.741, +0.867] | [+0.662, +0.911] | excl. ↑ | excl. ↑ | incl. |
| e5b | pope ensemble, epoch 50 | Halfvarson | +0.777 [+0.708, +0.843] | [+0.617, +0.895] | excl. ↑ | excl. ↑ | incl. |
| e5b | pope epoch 5 − epoch 1 | Halfvarson | -0.015 [-0.027, -0.003] | [-0.038, +0.005] | incl. | incl. | incl. |
| e5b | pope epoch 10 − epoch 1 | Halfvarson | -0.043 [-0.065, -0.018] | [-0.088, -0.002] | excl. ↓ | incl. | incl. |
| e5b | pope epoch 20 − epoch 1 | Halfvarson | -0.053 [-0.086, -0.018] | [-0.120, +0.013] | incl. | incl. | incl. |
| e5b | pope epoch 50 − epoch 1 | Halfvarson | -0.030 [-0.056, -0.000] | [-0.087, +0.021] | incl. | incl. | incl. |
| e5b | ce − pope, epoch 1 | Halfvarson | -0.016 [-0.024, -0.008] | [-0.032, -0.003] | excl. ↓ | excl. ↓ | excl. ↓ |
| e5b | default_init − pope, epoch 1 | HMP2 | -0.023 [-0.038, -0.009] | [-0.045, -0.003] | excl. ↓ | excl. ↓ | excl. ↓ |
| e5b | linear − pope, epoch 50 | HMP2 | +0.143 [+0.032, +0.247] | [+0.005, +0.266] | excl. ↑ | excl. ↑ | excl. ↑ |
| e5b | linear − pope, epoch 1 | Halfvarson | -0.042 [-0.061, -0.024] | [-0.070, -0.020] | excl. ↓ | excl. ↓ | excl. ↓ |
| e5b | linear − pope, epoch 50 | Halfvarson | -0.054 [-0.090, -0.021] | [-0.120, +0.009] | incl. | incl. | incl. |
| e5b | no_dropout − pope, epoch 1 | Halfvarson | -0.004 [-0.008, -0.000] | [-0.011, +0.001] | incl. | incl. | incl. |
| e5b | no_dropout − pope, epoch 50 | Halfvarson | -0.092 [-0.124, -0.058] | [-0.162, -0.032] | excl. ↓ | excl. ↓ | incl. |

E4b (fresh linear heads, per seed): 50 CIs excluded 0.5 at sample level, 29 still do at `matched`.

Not re-checked (need raw arrays or cached features): E5c, the E10 label-shuffle null, the E5b logistic-regression sweep. AGP-IBD in-domain numbers also ignore repeated samples per participant.
