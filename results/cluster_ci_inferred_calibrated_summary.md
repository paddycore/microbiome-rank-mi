# Subject-clustered bootstrap: re-check of cross-study CIs

_Generated 2026-12-08 17:26 by `src/cluster_recheck.py`._

1000 resamples of subjects with replacement (all of a drawn subject's samples kept), seed 0, percentile 95% CI; draws with one class are skipped. Sample-level column = the method used so far.

**Sensitivity analysis: clusters are INFERRED from taxa similarity (level `calibrated`, src/infer_clusters.py), not patient IDs.**

| Cohort | Samples | Subjects | Mean samples/subject | Max |
|---|---|---|---|---|
| HMP2 | 197 | 81 | 2.43 | 12 |
| Halfvarson | 564 | 118 | 4.78 | 24 |

**69 of 216 verdicts change**; 95 sample-level CIs excluded the null, 26 still do. Median CI width ratio (subject / sample): 1.54.


## Verdicts that change

| Section | Comparison | Cohort | Estimate, sample CI | Subject CI | Verdict |
|---|---|---|---|---|---|
| repro | Pope's ensemble (sorted) | HMP2 | +0.686 [+0.582, +0.774] | [+0.494, +0.829] | above → includes |
| phase0 | clr − ra (RF balanced) | Halfvarson | -0.206 [-0.300, -0.110] | [-0.499, +0.007] | below → includes |
| phase0 | clr − ra (RF unweighted) | HMP2 | +0.066 [+0.004, +0.124] | [-0.018, +0.141] | above → includes |
| e4 | top32 − sorted | HMP2 | +0.088 [+0.018, +0.168] | [-0.021, +0.219] | above → includes |
| e4 | top128 − sorted | HMP2 | +0.027 [+0.003, +0.055] | [-0.010, +0.060] | above → includes |
| e4 | rand16 − top16 | HMP2 | -0.157 [-0.270, -0.054] | [-0.279, +0.027] | below → includes |
| e4 | rand32 − sorted | HMP2 | -0.095 [-0.181, -0.014] | [-0.208, +0.056] | below → includes |
| e4 | rand64 − sorted | HMP2 | -0.110 [-0.198, -0.024] | [-0.235, +0.055] | below → includes |
| e4 | rand128 − top128 | HMP2 | -0.066 [-0.133, -0.005] | [-0.158, +0.050] | below → includes |
| e4 | top64 − sorted | Halfvarson | -0.140 [-0.203, -0.080] | [-0.254, +0.016] | below → includes |
| e4 | top128 − sorted | Halfvarson | -0.045 [-0.091, -0.001] | [-0.138, +0.068] | below → includes |
| e4 | rand64 − sorted | Halfvarson | -0.134 [-0.181, -0.080] | [-0.226, +0.001] | below → includes |
| e4 | rand128 − sorted | Halfvarson | -0.101 [-0.145, -0.055] | [-0.171, +0.010] | below → includes |
| e4 | rand128 − top128 | Halfvarson | -0.056 [-0.105, -0.007] | [-0.183, +0.014] | below → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | Halfvarson | +0.650 [+0.572, +0.726] | [+0.423, +0.859] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | Halfvarson | +0.641 [+0.566, +0.716] | [+0.434, +0.847] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 2 | Halfvarson | +0.651 [+0.576, +0.727] | [+0.436, +0.853] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 3 | Halfvarson | +0.648 [+0.571, +0.724] | [+0.429, +0.850] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 4 | Halfvarson | +0.655 [+0.580, +0.730] | [+0.462, +0.857] | above → includes |
| e4b | cls_None_shuffled-sorted seed 0 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.453, +0.853] | above → includes |
| e4b | cls_None_shuffled-sorted seed 1 | Halfvarson | +0.657 [+0.584, +0.730] | [+0.471, +0.851] | above → includes |
| e4b | cls_None_shuffled-sorted seed 2 | Halfvarson | +0.663 [+0.590, +0.736] | [+0.475, +0.856] | above → includes |
| e4b | cls_None_shuffled-sorted seed 3 | Halfvarson | +0.654 [+0.579, +0.729] | [+0.460, +0.851] | above → includes |
| e4b | cls_None_shuffled-sorted seed 4 | Halfvarson | +0.657 [+0.581, +0.733] | [+0.470, +0.846] | above → includes |
| e4b | cls_None_sorted-shuffled seed 0 | Halfvarson | +0.658 [+0.580, +0.733] | [+0.444, +0.847] | above → includes |
| e4b | cls_None_sorted-shuffled seed 1 | Halfvarson | +0.657 [+0.583, +0.731] | [+0.453, +0.842] | above → includes |
| e4b | cls_None_sorted-shuffled seed 2 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.453, +0.844] | above → includes |
| e4b | cls_None_sorted-shuffled seed 3 | Halfvarson | +0.665 [+0.588, +0.741] | [+0.467, +0.854] | above → includes |
| e4b | cls_None_sorted-shuffled seed 4 | Halfvarson | +0.667 [+0.588, +0.740] | [+0.467, +0.854] | above → includes |
| e4b | cls_None_sorted-sorted seed 0 | Halfvarson | +0.666 [+0.591, +0.739] | [+0.478, +0.845] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.604 [+0.534, +0.675] | [+0.429, +0.772] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.608 [+0.541, +0.673] | [+0.442, +0.762] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.613 [+0.549, +0.679] | [+0.447, +0.765] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.606 [+0.537, +0.676] | [+0.437, +0.761] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.600 [+0.532, +0.668] | [+0.431, +0.765] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | Halfvarson | +0.613 [+0.548, +0.678] | [+0.454, +0.768] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 1 | Halfvarson | +0.624 [+0.559, +0.687] | [+0.474, +0.769] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 2 | Halfvarson | +0.629 [+0.565, +0.693] | [+0.478, +0.774] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 3 | Halfvarson | +0.615 [+0.547, +0.681] | [+0.453, +0.761] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 4 | Halfvarson | +0.607 [+0.542, +0.673] | [+0.453, +0.767] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 0 | Halfvarson | +0.634 [+0.567, +0.699] | [+0.478, +0.765] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 1 | Halfvarson | +0.635 [+0.570, +0.700] | [+0.478, +0.765] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 2 | Halfvarson | +0.631 [+0.565, +0.695] | [+0.469, +0.759] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 3 | Halfvarson | +0.642 [+0.575, +0.707] | [+0.492, +0.776] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 4 | Halfvarson | +0.637 [+0.571, +0.700] | [+0.479, +0.770] | above → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | Halfvarson | +0.428 [+0.371, +0.492] | [+0.343, +0.535] | below → includes |
| e4b | mean_None_shuffled-sorted seed 1 | Halfvarson | +0.433 [+0.374, +0.497] | [+0.346, +0.537] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.355 [+0.295, +0.423] | [+0.250, +0.517] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.397 [+0.335, +0.464] | [+0.294, +0.556] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.373 [+0.313, +0.438] | [+0.282, +0.528] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.349 [+0.286, +0.416] | [+0.232, +0.534] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 0 | Halfvarson | +0.355 [+0.295, +0.422] | [+0.243, +0.528] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 2 | Halfvarson | +0.395 [+0.332, +0.461] | [+0.288, +0.563] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 3 | Halfvarson | +0.374 [+0.315, +0.440] | [+0.281, +0.514] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 4 | Halfvarson | +0.351 [+0.289, +0.420] | [+0.226, +0.537] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 0 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.277, +0.579] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.273, +0.580] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | Halfvarson | +0.412 [+0.348, +0.479] | [+0.276, +0.578] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | Halfvarson | +0.413 [+0.348, +0.482] | [+0.276, +0.579] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | Halfvarson | +0.410 [+0.344, +0.479] | [+0.278, +0.573] | below → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | Halfvarson | +0.416 [+0.350, +0.485] | [+0.277, +0.582] | below → includes |
| e5b | pope ensemble, epoch 1 | HMP2 | +0.653 [+0.550, +0.746] | [+0.456, +0.795] | above → includes |
| e5b | pope epoch 20 − epoch 1 | HMP2 | -0.141 [-0.230, -0.045] | [-0.265, +0.019] | below → includes |
| e5b | pope epoch 5 − epoch 1 | Halfvarson | -0.015 [-0.027, -0.003] | [-0.042, +0.012] | below → includes |
| e5b | pope epoch 10 − epoch 1 | Halfvarson | -0.043 [-0.064, -0.018] | [-0.093, +0.015] | below → includes |
| e5b | pope epoch 20 − epoch 1 | Halfvarson | -0.053 [-0.086, -0.018] | [-0.127, +0.037] | below → includes |
| e5b | pope epoch 50 − epoch 1 | Halfvarson | -0.030 [-0.056, -0.000] | [-0.098, +0.044] | below → includes |
| e5b | linear − pope, epoch 50 | Halfvarson | -0.054 [-0.090, -0.021] | [-0.114, +0.040] | below → includes |
| e5b | no_dropout − pope, epoch 1 | Halfvarson | -0.004 [-0.008, -0.000] | [-0.013, +0.002] | below → includes |

## All comparisons

| Section | Comparison | Cohort | Estimate, sample CI | Subject CI | Verdict |
|---|---|---|---|---|---|
| repro | Pope's ensemble (sorted) | HMP2 | +0.686 [+0.582, +0.774] | [+0.494, +0.829] | above → includes |
| repro | Pope's ensemble (sorted) | Halfvarson | +0.830 [+0.769, +0.886] | [+0.628, +0.918] | above → above |
| phase0 | pa − ra (RF balanced) | HMP2 | -0.004 [-0.051, +0.042] | [-0.068, +0.068] | includes → includes |
| phase0 | rank_within − ra (RF balanced) | HMP2 | -0.049 [-0.103, +0.001] | [-0.125, +0.018] | includes → includes |
| phase0 | clr − ra (RF balanced) | HMP2 | -0.218 [-0.314, -0.114] | [-0.314, -0.080] | below → below |
| phase0 | rank_raw − ra (RF balanced) | HMP2 | -0.031 [-0.081, +0.020] | [-0.104, +0.041] | includes → includes |
| phase0 | pa − ra (RF balanced) | Halfvarson | +0.020 [-0.011, +0.052] | [-0.051, +0.094] | includes → includes |
| phase0 | rank_within − ra (RF balanced) | Halfvarson | -0.029 [-0.072, +0.012] | [-0.134, +0.057] | includes → includes |
| phase0 | clr − ra (RF balanced) | Halfvarson | -0.206 [-0.300, -0.110] | [-0.499, +0.007] | below → includes |
| phase0 | rank_raw − ra (RF balanced) | Halfvarson | -0.019 [-0.065, +0.028] | [-0.122, +0.071] | includes → includes |
| phase0 | pa − ra (RF unweighted) | HMP2 | -0.009 [-0.099, +0.076] | [-0.102, +0.118] | includes → includes |
| phase0 | rank_within − ra (RF unweighted) | HMP2 | -0.090 [-0.199, +0.013] | [-0.197, +0.074] | includes → includes |
| phase0 | clr − ra (RF unweighted) | HMP2 | +0.066 [+0.004, +0.124] | [-0.018, +0.141] | above → includes |
| phase0 | rank_raw − ra (RF unweighted) | HMP2 | -0.101 [-0.212, +0.006] | [-0.218, +0.082] | includes → includes |
| phase0 | pa − ra (RF unweighted) | Halfvarson | +0.042 [-0.012, +0.096] | [-0.017, +0.128] | includes → includes |
| phase0 | rank_within − ra (RF unweighted) | Halfvarson | +0.005 [-0.050, +0.061] | [-0.049, +0.100] | includes → includes |
| phase0 | clr − ra (RF unweighted) | Halfvarson | +0.092 [+0.065, +0.122] | [+0.053, +0.134] | above → above |
| phase0 | rank_raw − ra (RF unweighted) | Halfvarson | +0.022 [-0.033, +0.077] | [-0.027, +0.104] | includes → includes |
| e4 | ties − sorted | HMP2 | +0.001 [-0.001, +0.002] | [-0.001, +0.002] | includes → includes |
| e4 | shuffle − sorted | HMP2 | +0.020 [+0.009, +0.033] | [+0.005, +0.040] | above → above |
| e4 | reverse − sorted | HMP2 | +0.039 [+0.019, +0.062] | [+0.012, +0.073] | above → above |
| e4 | pope_dropout − sorted | HMP2 | -0.008 [-0.017, +0.000] | [-0.018, +0.004] | includes → includes |
| e4 | top16 − sorted | HMP2 | +0.076 [-0.009, +0.178] | [-0.068, +0.231] | includes → includes |
| e4 | top32 − sorted | HMP2 | +0.088 [+0.018, +0.168] | [-0.021, +0.219] | above → includes |
| e4 | top64 − sorted | HMP2 | +0.094 [+0.041, +0.157] | [+0.008, +0.200] | above → above |
| e4 | top128 − sorted | HMP2 | +0.027 [+0.003, +0.055] | [-0.010, +0.060] | above → includes |
| e4 | top256 − sorted | HMP2 | -0.002 [-0.006, -0.000] | [-0.006, -0.000] | below → below |
| e4 | rand16 − sorted | HMP2 | -0.081 [-0.170, +0.009] | [-0.205, +0.090] | includes → includes |
| e4 | rand16 − top16 | HMP2 | -0.157 [-0.270, -0.054] | [-0.279, +0.027] | below → includes |
| e4 | rand32 − sorted | HMP2 | -0.095 [-0.181, -0.014] | [-0.208, +0.056] | below → includes |
| e4 | rand32 − top32 | HMP2 | -0.183 [-0.281, -0.094] | [-0.299, -0.021] | below → below |
| e4 | rand64 − sorted | HMP2 | -0.110 [-0.198, -0.024] | [-0.235, +0.055] | below → includes |
| e4 | rand64 − top64 | HMP2 | -0.204 [-0.306, -0.106] | [-0.335, -0.023] | below → below |
| e4 | rand128 − sorted | HMP2 | -0.039 [-0.092, +0.011] | [-0.118, +0.060] | includes → includes |
| e4 | rand128 − top128 | HMP2 | -0.066 [-0.133, -0.005] | [-0.158, +0.050] | below → includes |
| e4 | rand256 − sorted | HMP2 | -0.001 [-0.005, +0.002] | [-0.005, +0.002] | includes → includes |
| e4 | rand256 − top256 | HMP2 | +0.002 [-0.002, +0.007] | [-0.003, +0.007] | includes → includes |
| e4 | ties − sorted | Halfvarson | +0.000 [-0.001, +0.001] | [-0.000, +0.001] | includes → includes |
| e4 | shuffle − sorted | Halfvarson | -0.002 [-0.005, +0.001] | [-0.007, +0.005] | includes → includes |
| e4 | reverse − sorted | Halfvarson | -0.002 [-0.008, +0.004] | [-0.010, +0.007] | includes → includes |
| e4 | pope_dropout − sorted | Halfvarson | -0.005 [-0.012, +0.000] | [-0.010, +0.002] | includes → includes |
| e4 | top16 − sorted | Halfvarson | -0.217 [-0.296, -0.132] | [-0.402, -0.003] | below → below |
| e4 | top32 − sorted | Halfvarson | -0.208 [-0.283, -0.134] | [-0.336, -0.052] | below → below |
| e4 | top64 − sorted | Halfvarson | -0.140 [-0.203, -0.080] | [-0.254, +0.016] | below → includes |
| e4 | top128 − sorted | Halfvarson | -0.045 [-0.091, -0.001] | [-0.138, +0.068] | below → includes |
| e4 | top256 − sorted | Halfvarson | -0.005 [-0.029, +0.023] | [-0.035, +0.068] | includes → includes |
| e4 | rand16 − sorted | Halfvarson | -0.265 [-0.324, -0.203] | [-0.378, -0.067] | below → below |
| e4 | rand16 − top16 | Halfvarson | -0.048 [-0.126, +0.026] | [-0.156, +0.191] | includes → includes |
| e4 | rand32 − sorted | Halfvarson | -0.211 [-0.261, -0.155] | [-0.302, -0.072] | below → below |
| e4 | rand32 − top32 | Halfvarson | -0.002 [-0.072, +0.068] | [-0.050, +0.089] | includes → includes |
| e4 | rand64 − sorted | Halfvarson | -0.134 [-0.181, -0.080] | [-0.226, +0.001] | below → includes |
| e4 | rand64 − top64 | Halfvarson | +0.006 [-0.052, +0.066] | [-0.133, +0.084] | includes → includes |
| e4 | rand128 − sorted | Halfvarson | -0.101 [-0.145, -0.055] | [-0.171, +0.010] | below → includes |
| e4 | rand128 − top128 | Halfvarson | -0.056 [-0.105, -0.007] | [-0.183, +0.014] | below → includes |
| e4 | rand256 − sorted | Halfvarson | -0.016 [-0.044, +0.014] | [-0.058, +0.044] | includes → includes |
| e4 | rand256 − top256 | Halfvarson | -0.012 [-0.042, +0.016] | [-0.075, +0.037] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | HMP2 | +0.398 [+0.300, +0.504] | [+0.276, +0.538] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | Halfvarson | +0.650 [+0.572, +0.726] | [+0.423, +0.859] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | HMP2 | +0.427 [+0.329, +0.531] | [+0.304, +0.566] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | Halfvarson | +0.641 [+0.566, +0.716] | [+0.434, +0.847] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 2 | HMP2 | +0.433 [+0.332, +0.540] | [+0.308, +0.570] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 2 | Halfvarson | +0.651 [+0.576, +0.727] | [+0.436, +0.853] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 3 | HMP2 | +0.439 [+0.337, +0.544] | [+0.312, +0.573] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 3 | Halfvarson | +0.648 [+0.571, +0.724] | [+0.429, +0.850] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 4 | HMP2 | +0.427 [+0.328, +0.534] | [+0.305, +0.562] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 4 | Halfvarson | +0.655 [+0.580, +0.730] | [+0.462, +0.857] | above → includes |
| e4b | cls_None_shuffled-sorted seed 0 | HMP2 | +0.413 [+0.311, +0.520] | [+0.292, +0.560] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 0 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.453, +0.853] | above → includes |
| e4b | cls_None_shuffled-sorted seed 1 | HMP2 | +0.406 [+0.307, +0.514] | [+0.281, +0.560] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 1 | Halfvarson | +0.657 [+0.584, +0.730] | [+0.471, +0.851] | above → includes |
| e4b | cls_None_shuffled-sorted seed 2 | HMP2 | +0.413 [+0.310, +0.521] | [+0.288, +0.561] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 2 | Halfvarson | +0.663 [+0.590, +0.736] | [+0.475, +0.856] | above → includes |
| e4b | cls_None_shuffled-sorted seed 3 | HMP2 | +0.415 [+0.317, +0.523] | [+0.288, +0.567] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 3 | Halfvarson | +0.654 [+0.579, +0.729] | [+0.460, +0.851] | above → includes |
| e4b | cls_None_shuffled-sorted seed 4 | HMP2 | +0.424 [+0.319, +0.533] | [+0.298, +0.572] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 4 | Halfvarson | +0.657 [+0.581, +0.733] | [+0.470, +0.846] | above → includes |
| e4b | cls_None_sorted-shuffled seed 0 | HMP2 | +0.420 [+0.322, +0.522] | [+0.299, +0.551] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 0 | Halfvarson | +0.658 [+0.580, +0.733] | [+0.444, +0.847] | above → includes |
| e4b | cls_None_sorted-shuffled seed 1 | HMP2 | +0.427 [+0.329, +0.530] | [+0.305, +0.556] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 1 | Halfvarson | +0.657 [+0.583, +0.731] | [+0.453, +0.842] | above → includes |
| e4b | cls_None_sorted-shuffled seed 2 | HMP2 | +0.438 [+0.340, +0.541] | [+0.314, +0.575] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 2 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.453, +0.844] | above → includes |
| e4b | cls_None_sorted-shuffled seed 3 | HMP2 | +0.436 [+0.340, +0.538] | [+0.316, +0.567] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 3 | Halfvarson | +0.665 [+0.588, +0.741] | [+0.467, +0.854] | above → includes |
| e4b | cls_None_sorted-shuffled seed 4 | HMP2 | +0.429 [+0.330, +0.530] | [+0.310, +0.558] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 4 | Halfvarson | +0.667 [+0.588, +0.740] | [+0.467, +0.854] | above → includes |
| e4b | cls_None_sorted-sorted seed 0 | HMP2 | +0.427 [+0.325, +0.536] | [+0.302, +0.567] | includes → includes |
| e4b | cls_None_sorted-sorted seed 0 | Halfvarson | +0.666 [+0.591, +0.739] | [+0.478, +0.845] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 0 | HMP2 | +0.458 [+0.370, +0.554] | [+0.331, +0.583] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.604 [+0.534, +0.675] | [+0.429, +0.772] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | HMP2 | +0.498 [+0.409, +0.595] | [+0.368, +0.618] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.608 [+0.541, +0.673] | [+0.442, +0.762] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 2 | HMP2 | +0.500 [+0.404, +0.602] | [+0.368, +0.630] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.613 [+0.549, +0.679] | [+0.447, +0.765] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 3 | HMP2 | +0.519 [+0.428, +0.616] | [+0.389, +0.635] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.606 [+0.537, +0.676] | [+0.437, +0.761] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | HMP2 | +0.502 [+0.410, +0.599] | [+0.370, +0.624] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.600 [+0.532, +0.668] | [+0.431, +0.765] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | HMP2 | +0.489 [+0.393, +0.590] | [+0.363, +0.620] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | Halfvarson | +0.613 [+0.548, +0.678] | [+0.454, +0.768] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 1 | HMP2 | +0.481 [+0.385, +0.579] | [+0.359, +0.608] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 1 | Halfvarson | +0.624 [+0.559, +0.687] | [+0.474, +0.769] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 2 | HMP2 | +0.488 [+0.390, +0.589] | [+0.362, +0.617] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 2 | Halfvarson | +0.629 [+0.565, +0.693] | [+0.478, +0.774] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 3 | HMP2 | +0.495 [+0.397, +0.595] | [+0.370, +0.626] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 3 | Halfvarson | +0.615 [+0.547, +0.681] | [+0.453, +0.761] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 4 | HMP2 | +0.496 [+0.398, +0.597] | [+0.372, +0.619] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 4 | Halfvarson | +0.607 [+0.542, +0.673] | [+0.453, +0.767] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 0 | HMP2 | +0.466 [+0.377, +0.564] | [+0.342, +0.578] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 0 | Halfvarson | +0.634 [+0.567, +0.699] | [+0.478, +0.765] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 1 | HMP2 | +0.479 [+0.390, +0.572] | [+0.356, +0.591] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 1 | Halfvarson | +0.635 [+0.570, +0.700] | [+0.478, +0.765] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 2 | HMP2 | +0.498 [+0.406, +0.597] | [+0.369, +0.613] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 2 | Halfvarson | +0.631 [+0.565, +0.695] | [+0.469, +0.759] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 3 | HMP2 | +0.490 [+0.396, +0.589] | [+0.366, +0.599] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 3 | Halfvarson | +0.642 [+0.575, +0.707] | [+0.492, +0.776] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 4 | HMP2 | +0.481 [+0.392, +0.574] | [+0.356, +0.596] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 4 | Halfvarson | +0.637 [+0.571, +0.700] | [+0.479, +0.770] | above → includes |
| e4b | cls_balanced_sorted-sorted seed 0 | HMP2 | +0.495 [+0.399, +0.593] | [+0.368, +0.613] | includes → includes |
| e4b | cls_balanced_sorted-sorted seed 0 | Halfvarson | +0.644 [+0.578, +0.705] | [+0.501, +0.766] | above → above |
| e4b | mean_None_shuffled-shuffled seed 0 | HMP2 | +0.457 [+0.368, +0.541] | [+0.333, +0.597] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 0 | Halfvarson | +0.451 [+0.393, +0.516] | [+0.356, +0.563] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | HMP2 | +0.458 [+0.366, +0.548] | [+0.340, +0.597] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | Halfvarson | +0.428 [+0.371, +0.492] | [+0.343, +0.535] | below → includes |
| e4b | mean_None_shuffled-shuffled seed 2 | HMP2 | +0.458 [+0.369, +0.544] | [+0.331, +0.594] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 2 | Halfvarson | +0.473 [+0.411, +0.537] | [+0.382, +0.577] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 3 | HMP2 | +0.471 [+0.384, +0.561] | [+0.351, +0.599] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 3 | Halfvarson | +0.449 [+0.389, +0.512] | [+0.367, +0.546] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 4 | HMP2 | +0.461 [+0.369, +0.550] | [+0.330, +0.594] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 4 | Halfvarson | +0.435 [+0.377, +0.501] | [+0.345, +0.550] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 0 | HMP2 | +0.431 [+0.345, +0.518] | [+0.319, +0.562] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 0 | Halfvarson | +0.453 [+0.394, +0.518] | [+0.362, +0.563] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 1 | HMP2 | +0.419 [+0.330, +0.508] | [+0.307, +0.559] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 1 | Halfvarson | +0.433 [+0.374, +0.497] | [+0.346, +0.537] | below → includes |
| e4b | mean_None_shuffled-sorted seed 2 | HMP2 | +0.422 [+0.333, +0.507] | [+0.310, +0.549] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 2 | Halfvarson | +0.470 [+0.408, +0.535] | [+0.375, +0.579] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 3 | HMP2 | +0.418 [+0.330, +0.508] | [+0.304, +0.558] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 3 | Halfvarson | +0.449 [+0.388, +0.513] | [+0.365, +0.545] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 4 | HMP2 | +0.419 [+0.332, +0.507] | [+0.304, +0.561] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 4 | Halfvarson | +0.437 [+0.379, +0.503] | [+0.345, +0.555] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 0 | HMP2 | +0.489 [+0.399, +0.576] | [+0.357, +0.621] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 0 | Halfvarson | +0.467 [+0.407, +0.535] | [+0.367, +0.583] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 1 | HMP2 | +0.490 [+0.396, +0.578] | [+0.362, +0.623] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 1 | Halfvarson | +0.464 [+0.403, +0.532] | [+0.365, +0.576] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 2 | HMP2 | +0.502 [+0.413, +0.593] | [+0.367, +0.635] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 2 | Halfvarson | +0.466 [+0.407, +0.534] | [+0.369, +0.578] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 3 | HMP2 | +0.504 [+0.412, +0.593] | [+0.375, +0.634] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 3 | Halfvarson | +0.470 [+0.410, +0.536] | [+0.375, +0.582] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 4 | HMP2 | +0.492 [+0.400, +0.580] | [+0.353, +0.624] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 4 | Halfvarson | +0.465 [+0.405, +0.534] | [+0.375, +0.574] | includes → includes |
| e4b | mean_None_sorted-sorted seed 0 | HMP2 | +0.470 [+0.379, +0.559] | [+0.343, +0.608] | includes → includes |
| e4b | mean_None_sorted-sorted seed 0 | Halfvarson | +0.470 [+0.410, +0.539] | [+0.373, +0.581] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 0 | HMP2 | +0.526 [+0.423, +0.623] | [+0.399, +0.657] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.355 [+0.295, +0.423] | [+0.250, +0.517] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 1 | HMP2 | +0.521 [+0.419, +0.614] | [+0.407, +0.665] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.339 [+0.280, +0.404] | [+0.230, +0.498] | below → below |
| e4b | mean_balanced_shuffled-shuffled seed 2 | HMP2 | +0.528 [+0.424, +0.620] | [+0.397, +0.654] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.397 [+0.335, +0.464] | [+0.294, +0.556] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 3 | HMP2 | +0.542 [+0.446, +0.636] | [+0.424, +0.666] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.373 [+0.313, +0.438] | [+0.282, +0.528] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 4 | HMP2 | +0.533 [+0.430, +0.623] | [+0.403, +0.665] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.349 [+0.286, +0.416] | [+0.232, +0.534] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 0 | HMP2 | +0.495 [+0.395, +0.589] | [+0.382, +0.632] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 0 | Halfvarson | +0.355 [+0.295, +0.422] | [+0.243, +0.528] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 1 | HMP2 | +0.481 [+0.380, +0.576] | [+0.365, +0.629] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 1 | Halfvarson | +0.338 [+0.278, +0.402] | [+0.229, +0.495] | below → below |
| e4b | mean_balanced_shuffled-sorted seed 2 | HMP2 | +0.504 [+0.405, +0.598] | [+0.387, +0.630] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 2 | Halfvarson | +0.395 [+0.332, +0.461] | [+0.288, +0.563] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 3 | HMP2 | +0.479 [+0.380, +0.580] | [+0.363, +0.625] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 3 | Halfvarson | +0.374 [+0.315, +0.440] | [+0.281, +0.514] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 4 | HMP2 | +0.489 [+0.390, +0.585] | [+0.371, +0.640] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 4 | Halfvarson | +0.351 [+0.289, +0.420] | [+0.226, +0.537] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 0 | HMP2 | +0.543 [+0.444, +0.642] | [+0.417, +0.669] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 0 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.277, +0.579] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | HMP2 | +0.545 [+0.442, +0.639] | [+0.427, +0.687] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.273, +0.580] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | HMP2 | +0.546 [+0.447, +0.639] | [+0.417, +0.678] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | Halfvarson | +0.412 [+0.348, +0.479] | [+0.276, +0.578] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | HMP2 | +0.557 [+0.457, +0.651] | [+0.433, +0.691] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | Halfvarson | +0.413 [+0.348, +0.482] | [+0.276, +0.579] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | HMP2 | +0.554 [+0.454, +0.646] | [+0.429, +0.677] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | Halfvarson | +0.410 [+0.344, +0.479] | [+0.278, +0.573] | below → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | HMP2 | +0.539 [+0.442, +0.636] | [+0.412, +0.669] | includes → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | Halfvarson | +0.416 [+0.350, +0.485] | [+0.277, +0.582] | below → includes |
| e5b | pope ensemble, epoch 1 | HMP2 | +0.653 [+0.550, +0.746] | [+0.456, +0.795] | above → includes |
| e5b | pope ensemble, epoch 50 | HMP2 | +0.473 [+0.386, +0.571] | [+0.344, +0.601] | includes → includes |
| e5b | pope epoch 5 − epoch 1 | HMP2 | -0.076 [-0.116, -0.033] | [-0.143, -0.003] | below → below |
| e5b | pope epoch 10 − epoch 1 | HMP2 | -0.123 [-0.188, -0.060] | [-0.224, -0.007] | below → below |
| e5b | pope epoch 20 − epoch 1 | HMP2 | -0.141 [-0.230, -0.045] | [-0.265, +0.019] | below → includes |
| e5b | pope epoch 50 − epoch 1 | HMP2 | -0.180 [-0.288, -0.073] | [-0.323, -0.007] | below → below |
| e5b | pope ensemble, epoch 1 | Halfvarson | +0.808 [+0.741, +0.867] | [+0.604, +0.904] | above → above |
| e5b | pope ensemble, epoch 50 | Halfvarson | +0.777 [+0.708, +0.843] | [+0.537, +0.887] | above → above |
| e5b | pope epoch 5 − epoch 1 | Halfvarson | -0.015 [-0.027, -0.003] | [-0.042, +0.012] | below → includes |
| e5b | pope epoch 10 − epoch 1 | Halfvarson | -0.043 [-0.064, -0.018] | [-0.093, +0.015] | below → includes |
| e5b | pope epoch 20 − epoch 1 | Halfvarson | -0.053 [-0.086, -0.018] | [-0.127, +0.037] | below → includes |
| e5b | pope epoch 50 − epoch 1 | Halfvarson | -0.030 [-0.056, -0.000] | [-0.098, +0.044] | below → includes |
| e5b | ce − pope, epoch 1 | HMP2 | -0.012 [-0.025, +0.001] | [-0.030, +0.005] | includes → includes |
| e5b | ce − pope, epoch 50 | HMP2 | -0.002 [-0.020, +0.016] | [-0.022, +0.024] | includes → includes |
| e5b | ce − pope, epoch 1 | Halfvarson | -0.016 [-0.024, -0.008] | [-0.038, -0.001] | below → below |
| e5b | ce − pope, epoch 50 | Halfvarson | +0.012 [-0.007, +0.030] | [-0.015, +0.038] | includes → includes |
| e5b | class_weight − pope, epoch 1 | HMP2 | -0.015 [-0.034, +0.004] | [-0.042, +0.004] | includes → includes |
| e5b | class_weight − pope, epoch 50 | HMP2 | +0.038 [-0.003, +0.079] | [-0.021, +0.090] | includes → includes |
| e5b | class_weight − pope, epoch 1 | Halfvarson | -0.002 [-0.009, +0.005] | [-0.014, +0.011] | includes → includes |
| e5b | class_weight − pope, epoch 50 | Halfvarson | -0.002 [-0.012, +0.008] | [-0.013, +0.012] | includes → includes |
| e5b | default_init − pope, epoch 1 | HMP2 | -0.023 [-0.038, -0.009] | [-0.045, -0.003] | below → below |
| e5b | default_init − pope, epoch 50 | HMP2 | -0.007 [-0.021, +0.009] | [-0.024, +0.013] | includes → includes |
| e5b | default_init − pope, epoch 1 | Halfvarson | -0.001 [-0.004, +0.003] | [-0.006, +0.005] | includes → includes |
| e5b | default_init − pope, epoch 50 | Halfvarson | +0.004 [-0.001, +0.010] | [-0.007, +0.013] | includes → includes |
| e5b | linear − pope, epoch 1 | HMP2 | -0.024 [-0.052, +0.006] | [-0.059, +0.022] | includes → includes |
| e5b | linear − pope, epoch 50 | HMP2 | +0.143 [+0.032, +0.247] | [+0.005, +0.266] | above → above |
| e5b | linear − pope, epoch 1 | Halfvarson | -0.042 [-0.061, -0.024] | [-0.067, -0.010] | below → below |
| e5b | linear − pope, epoch 50 | Halfvarson | -0.054 [-0.090, -0.021] | [-0.114, +0.040] | below → includes |
| e5b | no_dropout − pope, epoch 1 | HMP2 | -0.001 [-0.008, +0.007] | [-0.008, +0.010] | includes → includes |
| e5b | no_dropout − pope, epoch 50 | HMP2 | +0.021 [-0.028, +0.074] | [-0.036, +0.095] | includes → includes |
| e5b | no_dropout − pope, epoch 1 | Halfvarson | -0.004 [-0.008, -0.000] | [-0.013, +0.002] | below → includes |
| e5b | no_dropout − pope, epoch 50 | Halfvarson | -0.092 [-0.124, -0.058] | [-0.147, -0.010] | below → below |
