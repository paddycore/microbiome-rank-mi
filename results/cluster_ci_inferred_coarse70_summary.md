# Subject-clustered bootstrap: re-check of cross-study CIs

_Generated 2026-12-08 17:26 by `src/cluster_recheck.py`._

1000 resamples of subjects with replacement (all of a drawn subject's samples kept), seed 0, percentile 95% CI; draws with one class are skipped. Sample-level column = the method used so far.

**Sensitivity analysis: clusters are INFERRED from taxa similarity (level `coarse70`, src/infer_clusters.py), not patient IDs.**

| Cohort | Samples | Subjects | Mean samples/subject | Max |
|---|---|---|---|---|
| HMP2 | 197 | 75 | 2.63 | 14 |
| Halfvarson | 564 | 101 | 5.58 | 53 |

**71 of 216 verdicts change**; 95 sample-level CIs excluded the null, 24 still do. Median CI width ratio (subject / sample): 1.66.


## Verdicts that change

| Section | Comparison | Cohort | Estimate, sample CI | Subject CI | Verdict |
|---|---|---|---|---|---|
| repro | Pope's ensemble (sorted) | HMP2 | +0.686 [+0.582, +0.774] | [+0.483, +0.831] | above → includes |
| repro | Pope's ensemble (sorted) | Halfvarson | +0.830 [+0.769, +0.886] | [+0.430, +0.921] | above → includes |
| phase0 | clr − ra (RF balanced) | Halfvarson | -0.206 [-0.300, -0.110] | [-0.570, +0.060] | below → includes |
| phase0 | clr − ra (RF unweighted) | HMP2 | +0.066 [+0.004, +0.124] | [-0.036, +0.148] | above → includes |
| e4 | top32 − sorted | HMP2 | +0.088 [+0.018, +0.168] | [-0.027, +0.222] | above → includes |
| e4 | top128 − sorted | HMP2 | +0.027 [+0.003, +0.055] | [-0.008, +0.061] | above → includes |
| e4 | rand16 − top16 | HMP2 | -0.157 [-0.270, -0.054] | [-0.298, +0.029] | below → includes |
| e4 | rand32 − sorted | HMP2 | -0.095 [-0.181, -0.014] | [-0.216, +0.062] | below → includes |
| e4 | rand64 − sorted | HMP2 | -0.110 [-0.198, -0.024] | [-0.242, +0.071] | below → includes |
| e4 | rand128 − top128 | HMP2 | -0.066 [-0.133, -0.005] | [-0.165, +0.063] | below → includes |
| e4 | top16 − sorted | Halfvarson | -0.217 [-0.296, -0.132] | [-0.378, +0.033] | below → includes |
| e4 | top32 − sorted | Halfvarson | -0.208 [-0.283, -0.134] | [-0.333, +0.005] | below → includes |
| e4 | top64 − sorted | Halfvarson | -0.140 [-0.203, -0.080] | [-0.263, +0.072] | below → includes |
| e4 | top128 − sorted | Halfvarson | -0.045 [-0.091, -0.001] | [-0.128, +0.118] | below → includes |
| e4 | rand16 − sorted | Halfvarson | -0.265 [-0.324, -0.203] | [-0.378, +0.105] | below → includes |
| e4 | rand32 − sorted | Halfvarson | -0.211 [-0.261, -0.155] | [-0.310, +0.022] | below → includes |
| e4 | rand64 − sorted | Halfvarson | -0.134 [-0.181, -0.080] | [-0.220, +0.072] | below → includes |
| e4 | rand128 − sorted | Halfvarson | -0.101 [-0.145, -0.055] | [-0.171, +0.055] | below → includes |
| e4 | rand128 − top128 | Halfvarson | -0.056 [-0.105, -0.007] | [-0.200, +0.015] | below → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | Halfvarson | +0.650 [+0.572, +0.726] | [+0.467, +0.909] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | Halfvarson | +0.641 [+0.566, +0.716] | [+0.450, +0.904] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 2 | Halfvarson | +0.651 [+0.576, +0.727] | [+0.470, +0.916] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 3 | Halfvarson | +0.648 [+0.571, +0.724] | [+0.460, +0.914] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 4 | Halfvarson | +0.655 [+0.580, +0.730] | [+0.462, +0.926] | above → includes |
| e4b | cls_None_shuffled-sorted seed 0 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.489, +0.909] | above → includes |
| e4b | cls_None_shuffled-sorted seed 1 | Halfvarson | +0.657 [+0.584, +0.730] | [+0.474, +0.905] | above → includes |
| e4b | cls_None_shuffled-sorted seed 2 | Halfvarson | +0.663 [+0.590, +0.736] | [+0.491, +0.919] | above → includes |
| e4b | cls_None_shuffled-sorted seed 3 | Halfvarson | +0.654 [+0.579, +0.729] | [+0.446, +0.913] | above → includes |
| e4b | cls_None_shuffled-sorted seed 4 | Halfvarson | +0.657 [+0.581, +0.733] | [+0.474, +0.923] | above → includes |
| e4b | cls_None_sorted-shuffled seed 0 | Halfvarson | +0.658 [+0.580, +0.733] | [+0.489, +0.915] | above → includes |
| e4b | cls_None_sorted-shuffled seed 1 | Halfvarson | +0.657 [+0.583, +0.731] | [+0.496, +0.907] | above → includes |
| e4b | cls_None_sorted-shuffled seed 2 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.495, +0.908] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.604 [+0.534, +0.675] | [+0.462, +0.808] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.608 [+0.541, +0.673] | [+0.477, +0.804] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.613 [+0.549, +0.679] | [+0.481, +0.810] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.606 [+0.537, +0.676] | [+0.464, +0.801] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.600 [+0.532, +0.668] | [+0.456, +0.816] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | Halfvarson | +0.613 [+0.548, +0.678] | [+0.479, +0.805] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 1 | Halfvarson | +0.624 [+0.559, +0.687] | [+0.498, +0.807] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 3 | Halfvarson | +0.615 [+0.547, +0.681] | [+0.477, +0.797] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 4 | Halfvarson | +0.607 [+0.542, +0.673] | [+0.473, +0.823] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 0 | Halfvarson | +0.634 [+0.567, +0.699] | [+0.498, +0.807] | above → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | Halfvarson | +0.428 [+0.371, +0.492] | [+0.347, +0.561] | below → includes |
| e4b | mean_None_shuffled-sorted seed 1 | Halfvarson | +0.433 [+0.374, +0.497] | [+0.351, +0.568] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.355 [+0.295, +0.423] | [+0.248, +0.564] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.339 [+0.280, +0.404] | [+0.224, +0.561] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.397 [+0.335, +0.464] | [+0.277, +0.592] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.373 [+0.313, +0.438] | [+0.271, +0.589] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.349 [+0.286, +0.416] | [+0.223, +0.595] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 0 | Halfvarson | +0.355 [+0.295, +0.422] | [+0.226, +0.564] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 1 | Halfvarson | +0.338 [+0.278, +0.402] | [+0.219, +0.550] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 2 | Halfvarson | +0.395 [+0.332, +0.461] | [+0.266, +0.593] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 3 | Halfvarson | +0.374 [+0.315, +0.440] | [+0.265, +0.580] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 4 | Halfvarson | +0.351 [+0.289, +0.420] | [+0.216, +0.595] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 0 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.255, +0.618] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.243, +0.617] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | Halfvarson | +0.412 [+0.348, +0.479] | [+0.249, +0.612] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | Halfvarson | +0.413 [+0.348, +0.482] | [+0.249, +0.619] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | Halfvarson | +0.410 [+0.344, +0.479] | [+0.252, +0.610] | below → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | Halfvarson | +0.416 [+0.350, +0.485] | [+0.249, +0.615] | below → includes |
| e5b | pope ensemble, epoch 1 | HMP2 | +0.653 [+0.550, +0.746] | [+0.458, +0.796] | above → includes |
| e5b | pope epoch 20 − epoch 1 | HMP2 | -0.141 [-0.230, -0.045] | [-0.258, +0.015] | below → includes |
| e5b | pope ensemble, epoch 1 | Halfvarson | +0.808 [+0.741, +0.867] | [+0.381, +0.904] | above → includes |
| e5b | pope ensemble, epoch 50 | Halfvarson | +0.777 [+0.708, +0.843] | [+0.340, +0.888] | above → includes |
| e5b | pope epoch 5 − epoch 1 | Halfvarson | -0.015 [-0.027, -0.003] | [-0.044, +0.017] | below → includes |
| e5b | pope epoch 10 − epoch 1 | Halfvarson | -0.043 [-0.064, -0.018] | [-0.094, +0.032] | below → includes |
| e5b | pope epoch 20 − epoch 1 | Halfvarson | -0.053 [-0.086, -0.018] | [-0.127, +0.066] | below → includes |
| e5b | pope epoch 50 − epoch 1 | Halfvarson | -0.030 [-0.056, -0.000] | [-0.102, +0.065] | below → includes |
| e5b | linear − pope, epoch 50 | Halfvarson | -0.054 [-0.090, -0.021] | [-0.122, +0.054] | below → includes |
| e5b | no_dropout − pope, epoch 1 | Halfvarson | -0.004 [-0.008, -0.000] | [-0.014, +0.003] | below → includes |
| e5b | no_dropout − pope, epoch 50 | Halfvarson | -0.092 [-0.124, -0.058] | [-0.150, +0.019] | below → includes |

## All comparisons

| Section | Comparison | Cohort | Estimate, sample CI | Subject CI | Verdict |
|---|---|---|---|---|---|
| repro | Pope's ensemble (sorted) | HMP2 | +0.686 [+0.582, +0.774] | [+0.483, +0.831] | above → includes |
| repro | Pope's ensemble (sorted) | Halfvarson | +0.830 [+0.769, +0.886] | [+0.430, +0.921] | above → includes |
| phase0 | pa − ra (RF balanced) | HMP2 | -0.004 [-0.051, +0.042] | [-0.071, +0.064] | includes → includes |
| phase0 | rank_within − ra (RF balanced) | HMP2 | -0.049 [-0.103, +0.001] | [-0.127, +0.020] | includes → includes |
| phase0 | clr − ra (RF balanced) | HMP2 | -0.218 [-0.314, -0.114] | [-0.307, -0.102] | below → below |
| phase0 | rank_raw − ra (RF balanced) | HMP2 | -0.031 [-0.081, +0.020] | [-0.111, +0.040] | includes → includes |
| phase0 | pa − ra (RF balanced) | Halfvarson | +0.020 [-0.011, +0.052] | [-0.045, +0.111] | includes → includes |
| phase0 | rank_within − ra (RF balanced) | Halfvarson | -0.029 [-0.072, +0.012] | [-0.118, +0.074] | includes → includes |
| phase0 | clr − ra (RF balanced) | Halfvarson | -0.206 [-0.300, -0.110] | [-0.570, +0.060] | below → includes |
| phase0 | rank_raw − ra (RF balanced) | Halfvarson | -0.019 [-0.065, +0.028] | [-0.128, +0.088] | includes → includes |
| phase0 | pa − ra (RF unweighted) | HMP2 | -0.009 [-0.099, +0.076] | [-0.101, +0.113] | includes → includes |
| phase0 | rank_within − ra (RF unweighted) | HMP2 | -0.090 [-0.199, +0.013] | [-0.202, +0.062] | includes → includes |
| phase0 | clr − ra (RF unweighted) | HMP2 | +0.066 [+0.004, +0.124] | [-0.036, +0.148] | above → includes |
| phase0 | rank_raw − ra (RF unweighted) | HMP2 | -0.101 [-0.212, +0.006] | [-0.223, +0.067] | includes → includes |
| phase0 | pa − ra (RF unweighted) | Halfvarson | +0.042 [-0.012, +0.096] | [-0.018, +0.178] | includes → includes |
| phase0 | rank_within − ra (RF unweighted) | Halfvarson | +0.005 [-0.050, +0.061] | [-0.057, +0.143] | includes → includes |
| phase0 | clr − ra (RF unweighted) | Halfvarson | +0.092 [+0.065, +0.122] | [+0.037, +0.135] | above → above |
| phase0 | rank_raw − ra (RF unweighted) | Halfvarson | +0.022 [-0.033, +0.077] | [-0.030, +0.150] | includes → includes |
| e4 | ties − sorted | HMP2 | +0.001 [-0.001, +0.002] | [-0.001, +0.003] | includes → includes |
| e4 | shuffle − sorted | HMP2 | +0.020 [+0.009, +0.033] | [+0.004, +0.043] | above → above |
| e4 | reverse − sorted | HMP2 | +0.039 [+0.019, +0.062] | [+0.013, +0.077] | above → above |
| e4 | pope_dropout − sorted | HMP2 | -0.008 [-0.017, +0.000] | [-0.017, +0.004] | includes → includes |
| e4 | top16 − sorted | HMP2 | +0.076 [-0.009, +0.178] | [-0.074, +0.239] | includes → includes |
| e4 | top32 − sorted | HMP2 | +0.088 [+0.018, +0.168] | [-0.027, +0.222] | above → includes |
| e4 | top64 − sorted | HMP2 | +0.094 [+0.041, +0.157] | [+0.005, +0.199] | above → above |
| e4 | top128 − sorted | HMP2 | +0.027 [+0.003, +0.055] | [-0.008, +0.061] | above → includes |
| e4 | top256 − sorted | HMP2 | -0.002 [-0.006, -0.000] | [-0.006, -0.000] | below → below |
| e4 | rand16 − sorted | HMP2 | -0.081 [-0.170, +0.009] | [-0.205, +0.095] | includes → includes |
| e4 | rand16 − top16 | HMP2 | -0.157 [-0.270, -0.054] | [-0.298, +0.029] | below → includes |
| e4 | rand32 − sorted | HMP2 | -0.095 [-0.181, -0.014] | [-0.216, +0.062] | below → includes |
| e4 | rand32 − top32 | HMP2 | -0.183 [-0.281, -0.094] | [-0.309, -0.019] | below → below |
| e4 | rand64 − sorted | HMP2 | -0.110 [-0.198, -0.024] | [-0.242, +0.071] | below → includes |
| e4 | rand64 − top64 | HMP2 | -0.204 [-0.306, -0.106] | [-0.350, -0.017] | below → below |
| e4 | rand128 − sorted | HMP2 | -0.039 [-0.092, +0.011] | [-0.125, +0.069] | includes → includes |
| e4 | rand128 − top128 | HMP2 | -0.066 [-0.133, -0.005] | [-0.165, +0.063] | below → includes |
| e4 | rand256 − sorted | HMP2 | -0.001 [-0.005, +0.002] | [-0.005, +0.002] | includes → includes |
| e4 | rand256 − top256 | HMP2 | +0.002 [-0.002, +0.007] | [-0.003, +0.007] | includes → includes |
| e4 | ties − sorted | Halfvarson | +0.000 [-0.001, +0.001] | [-0.001, +0.001] | includes → includes |
| e4 | shuffle − sorted | Halfvarson | -0.002 [-0.005, +0.001] | [-0.007, +0.005] | includes → includes |
| e4 | reverse − sorted | Halfvarson | -0.002 [-0.008, +0.004] | [-0.010, +0.009] | includes → includes |
| e4 | pope_dropout − sorted | Halfvarson | -0.005 [-0.012, +0.000] | [-0.011, +0.003] | includes → includes |
| e4 | top16 − sorted | Halfvarson | -0.217 [-0.296, -0.132] | [-0.378, +0.033] | below → includes |
| e4 | top32 − sorted | Halfvarson | -0.208 [-0.283, -0.134] | [-0.333, +0.005] | below → includes |
| e4 | top64 − sorted | Halfvarson | -0.140 [-0.203, -0.080] | [-0.263, +0.072] | below → includes |
| e4 | top128 − sorted | Halfvarson | -0.045 [-0.091, -0.001] | [-0.128, +0.118] | below → includes |
| e4 | top256 − sorted | Halfvarson | -0.005 [-0.029, +0.023] | [-0.034, +0.118] | includes → includes |
| e4 | rand16 − sorted | Halfvarson | -0.265 [-0.324, -0.203] | [-0.378, +0.105] | below → includes |
| e4 | rand16 − top16 | Halfvarson | -0.048 [-0.126, +0.026] | [-0.169, +0.146] | includes → includes |
| e4 | rand32 − sorted | Halfvarson | -0.211 [-0.261, -0.155] | [-0.310, +0.022] | below → includes |
| e4 | rand32 − top32 | Halfvarson | -0.002 [-0.072, +0.068] | [-0.053, +0.055] | includes → includes |
| e4 | rand64 − sorted | Halfvarson | -0.134 [-0.181, -0.080] | [-0.220, +0.072] | below → includes |
| e4 | rand64 − top64 | Halfvarson | +0.006 [-0.052, +0.066] | [-0.176, +0.087] | includes → includes |
| e4 | rand128 − sorted | Halfvarson | -0.101 [-0.145, -0.055] | [-0.171, +0.055] | below → includes |
| e4 | rand128 − top128 | Halfvarson | -0.056 [-0.105, -0.007] | [-0.200, +0.015] | below → includes |
| e4 | rand256 − sorted | Halfvarson | -0.016 [-0.044, +0.014] | [-0.058, +0.075] | includes → includes |
| e4 | rand256 − top256 | Halfvarson | -0.012 [-0.042, +0.016] | [-0.086, +0.051] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | HMP2 | +0.398 [+0.300, +0.504] | [+0.272, +0.541] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | Halfvarson | +0.650 [+0.572, +0.726] | [+0.467, +0.909] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | HMP2 | +0.427 [+0.329, +0.531] | [+0.296, +0.562] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | Halfvarson | +0.641 [+0.566, +0.716] | [+0.450, +0.904] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 2 | HMP2 | +0.433 [+0.332, +0.540] | [+0.295, +0.572] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 2 | Halfvarson | +0.651 [+0.576, +0.727] | [+0.470, +0.916] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 3 | HMP2 | +0.439 [+0.337, +0.544] | [+0.309, +0.578] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 3 | Halfvarson | +0.648 [+0.571, +0.724] | [+0.460, +0.914] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 4 | HMP2 | +0.427 [+0.328, +0.534] | [+0.296, +0.565] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 4 | Halfvarson | +0.655 [+0.580, +0.730] | [+0.462, +0.926] | above → includes |
| e4b | cls_None_shuffled-sorted seed 0 | HMP2 | +0.413 [+0.311, +0.520] | [+0.288, +0.556] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 0 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.489, +0.909] | above → includes |
| e4b | cls_None_shuffled-sorted seed 1 | HMP2 | +0.406 [+0.307, +0.514] | [+0.281, +0.555] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 1 | Halfvarson | +0.657 [+0.584, +0.730] | [+0.474, +0.905] | above → includes |
| e4b | cls_None_shuffled-sorted seed 2 | HMP2 | +0.413 [+0.310, +0.521] | [+0.286, +0.558] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 2 | Halfvarson | +0.663 [+0.590, +0.736] | [+0.491, +0.919] | above → includes |
| e4b | cls_None_shuffled-sorted seed 3 | HMP2 | +0.415 [+0.317, +0.523] | [+0.289, +0.561] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 3 | Halfvarson | +0.654 [+0.579, +0.729] | [+0.446, +0.913] | above → includes |
| e4b | cls_None_shuffled-sorted seed 4 | HMP2 | +0.424 [+0.319, +0.533] | [+0.294, +0.572] | includes → includes |
| e4b | cls_None_shuffled-sorted seed 4 | Halfvarson | +0.657 [+0.581, +0.733] | [+0.474, +0.923] | above → includes |
| e4b | cls_None_sorted-shuffled seed 0 | HMP2 | +0.420 [+0.322, +0.522] | [+0.295, +0.549] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 0 | Halfvarson | +0.658 [+0.580, +0.733] | [+0.489, +0.915] | above → includes |
| e4b | cls_None_sorted-shuffled seed 1 | HMP2 | +0.427 [+0.329, +0.530] | [+0.297, +0.557] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 1 | Halfvarson | +0.657 [+0.583, +0.731] | [+0.496, +0.907] | above → includes |
| e4b | cls_None_sorted-shuffled seed 2 | HMP2 | +0.438 [+0.340, +0.541] | [+0.298, +0.572] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 2 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.495, +0.908] | above → includes |
| e4b | cls_None_sorted-shuffled seed 3 | HMP2 | +0.436 [+0.340, +0.538] | [+0.310, +0.565] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 3 | Halfvarson | +0.665 [+0.588, +0.741] | [+0.509, +0.914] | above → above |
| e4b | cls_None_sorted-shuffled seed 4 | HMP2 | +0.429 [+0.330, +0.530] | [+0.301, +0.553] | includes → includes |
| e4b | cls_None_sorted-shuffled seed 4 | Halfvarson | +0.667 [+0.588, +0.740] | [+0.506, +0.915] | above → above |
| e4b | cls_None_sorted-sorted seed 0 | HMP2 | +0.427 [+0.325, +0.536] | [+0.299, +0.564] | includes → includes |
| e4b | cls_None_sorted-sorted seed 0 | Halfvarson | +0.666 [+0.591, +0.739] | [+0.508, +0.912] | above → above |
| e4b | cls_balanced_shuffled-shuffled seed 0 | HMP2 | +0.458 [+0.370, +0.554] | [+0.336, +0.581] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.604 [+0.534, +0.675] | [+0.462, +0.808] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | HMP2 | +0.498 [+0.409, +0.595] | [+0.354, +0.621] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.608 [+0.541, +0.673] | [+0.477, +0.804] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 2 | HMP2 | +0.500 [+0.404, +0.602] | [+0.366, +0.629] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.613 [+0.549, +0.679] | [+0.481, +0.810] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 3 | HMP2 | +0.519 [+0.428, +0.616] | [+0.375, +0.632] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.606 [+0.537, +0.676] | [+0.464, +0.801] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | HMP2 | +0.502 [+0.410, +0.599] | [+0.365, +0.628] | includes → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.600 [+0.532, +0.668] | [+0.456, +0.816] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | HMP2 | +0.489 [+0.393, +0.590] | [+0.363, +0.617] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | Halfvarson | +0.613 [+0.548, +0.678] | [+0.479, +0.805] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 1 | HMP2 | +0.481 [+0.385, +0.579] | [+0.354, +0.607] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 1 | Halfvarson | +0.624 [+0.559, +0.687] | [+0.498, +0.807] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 2 | HMP2 | +0.488 [+0.390, +0.589] | [+0.357, +0.618] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 2 | Halfvarson | +0.629 [+0.565, +0.693] | [+0.503, +0.820] | above → above |
| e4b | cls_balanced_shuffled-sorted seed 3 | HMP2 | +0.495 [+0.397, +0.595] | [+0.363, +0.615] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 3 | Halfvarson | +0.615 [+0.547, +0.681] | [+0.477, +0.797] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 4 | HMP2 | +0.496 [+0.398, +0.597] | [+0.363, +0.620] | includes → includes |
| e4b | cls_balanced_shuffled-sorted seed 4 | Halfvarson | +0.607 [+0.542, +0.673] | [+0.473, +0.823] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 0 | HMP2 | +0.466 [+0.377, +0.564] | [+0.343, +0.579] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 0 | Halfvarson | +0.634 [+0.567, +0.699] | [+0.498, +0.807] | above → includes |
| e4b | cls_balanced_sorted-shuffled seed 1 | HMP2 | +0.479 [+0.390, +0.572] | [+0.345, +0.592] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 1 | Halfvarson | +0.635 [+0.570, +0.700] | [+0.512, +0.806] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 2 | HMP2 | +0.498 [+0.406, +0.597] | [+0.371, +0.611] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 2 | Halfvarson | +0.631 [+0.565, +0.695] | [+0.507, +0.802] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 3 | HMP2 | +0.490 [+0.396, +0.589] | [+0.363, +0.603] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 3 | Halfvarson | +0.642 [+0.575, +0.707] | [+0.521, +0.816] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 4 | HMP2 | +0.481 [+0.392, +0.574] | [+0.354, +0.588] | includes → includes |
| e4b | cls_balanced_sorted-shuffled seed 4 | Halfvarson | +0.637 [+0.571, +0.700] | [+0.506, +0.813] | above → above |
| e4b | cls_balanced_sorted-sorted seed 0 | HMP2 | +0.495 [+0.399, +0.593] | [+0.363, +0.614] | includes → includes |
| e4b | cls_balanced_sorted-sorted seed 0 | Halfvarson | +0.644 [+0.578, +0.705] | [+0.523, +0.805] | above → above |
| e4b | mean_None_shuffled-shuffled seed 0 | HMP2 | +0.457 [+0.368, +0.541] | [+0.314, +0.579] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 0 | Halfvarson | +0.451 [+0.393, +0.516] | [+0.366, +0.604] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | HMP2 | +0.458 [+0.366, +0.548] | [+0.319, +0.586] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | Halfvarson | +0.428 [+0.371, +0.492] | [+0.347, +0.561] | below → includes |
| e4b | mean_None_shuffled-shuffled seed 2 | HMP2 | +0.458 [+0.369, +0.544] | [+0.308, +0.578] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 2 | Halfvarson | +0.473 [+0.411, +0.537] | [+0.383, +0.611] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 3 | HMP2 | +0.471 [+0.384, +0.561] | [+0.333, +0.588] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 3 | Halfvarson | +0.449 [+0.389, +0.512] | [+0.368, +0.568] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 4 | HMP2 | +0.461 [+0.369, +0.550] | [+0.315, +0.583] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 4 | Halfvarson | +0.435 [+0.377, +0.501] | [+0.349, +0.585] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 0 | HMP2 | +0.431 [+0.345, +0.518] | [+0.302, +0.559] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 0 | Halfvarson | +0.453 [+0.394, +0.518] | [+0.366, +0.602] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 1 | HMP2 | +0.419 [+0.330, +0.508] | [+0.285, +0.546] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 1 | Halfvarson | +0.433 [+0.374, +0.497] | [+0.351, +0.568] | below → includes |
| e4b | mean_None_shuffled-sorted seed 2 | HMP2 | +0.422 [+0.333, +0.507] | [+0.289, +0.541] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 2 | Halfvarson | +0.470 [+0.408, +0.535] | [+0.375, +0.614] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 3 | HMP2 | +0.418 [+0.330, +0.508] | [+0.288, +0.544] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 3 | Halfvarson | +0.449 [+0.388, +0.513] | [+0.363, +0.567] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 4 | HMP2 | +0.419 [+0.332, +0.507] | [+0.290, +0.549] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 4 | Halfvarson | +0.437 [+0.379, +0.503] | [+0.348, +0.593] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 0 | HMP2 | +0.489 [+0.399, +0.576] | [+0.343, +0.611] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 0 | Halfvarson | +0.467 [+0.407, +0.535] | [+0.379, +0.622] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 1 | HMP2 | +0.490 [+0.396, +0.578] | [+0.348, +0.617] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 1 | Halfvarson | +0.464 [+0.403, +0.532] | [+0.378, +0.614] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 2 | HMP2 | +0.502 [+0.413, +0.593] | [+0.352, +0.628] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 2 | Halfvarson | +0.466 [+0.407, +0.534] | [+0.380, +0.617] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 3 | HMP2 | +0.504 [+0.412, +0.593] | [+0.363, +0.624] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 3 | Halfvarson | +0.470 [+0.410, +0.536] | [+0.383, +0.618] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 4 | HMP2 | +0.492 [+0.400, +0.580] | [+0.341, +0.619] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 4 | Halfvarson | +0.465 [+0.405, +0.534] | [+0.379, +0.608] | includes → includes |
| e4b | mean_None_sorted-sorted seed 0 | HMP2 | +0.470 [+0.379, +0.559] | [+0.327, +0.593] | includes → includes |
| e4b | mean_None_sorted-sorted seed 0 | Halfvarson | +0.470 [+0.410, +0.539] | [+0.381, +0.620] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 0 | HMP2 | +0.526 [+0.423, +0.623] | [+0.391, +0.647] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.355 [+0.295, +0.423] | [+0.248, +0.564] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 1 | HMP2 | +0.521 [+0.419, +0.614] | [+0.395, +0.657] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.339 [+0.280, +0.404] | [+0.224, +0.561] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 2 | HMP2 | +0.528 [+0.424, +0.620] | [+0.384, +0.657] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.397 [+0.335, +0.464] | [+0.277, +0.592] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 3 | HMP2 | +0.542 [+0.446, +0.636] | [+0.413, +0.664] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.373 [+0.313, +0.438] | [+0.271, +0.589] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 4 | HMP2 | +0.533 [+0.430, +0.623] | [+0.393, +0.652] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.349 [+0.286, +0.416] | [+0.223, +0.595] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 0 | HMP2 | +0.495 [+0.395, +0.589] | [+0.370, +0.622] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 0 | Halfvarson | +0.355 [+0.295, +0.422] | [+0.226, +0.564] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 1 | HMP2 | +0.481 [+0.380, +0.576] | [+0.350, +0.613] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 1 | Halfvarson | +0.338 [+0.278, +0.402] | [+0.219, +0.550] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 2 | HMP2 | +0.504 [+0.405, +0.598] | [+0.372, +0.623] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 2 | Halfvarson | +0.395 [+0.332, +0.461] | [+0.266, +0.593] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 3 | HMP2 | +0.479 [+0.380, +0.580] | [+0.348, +0.615] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 3 | Halfvarson | +0.374 [+0.315, +0.440] | [+0.265, +0.580] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 4 | HMP2 | +0.489 [+0.390, +0.585] | [+0.354, +0.623] | includes → includes |
| e4b | mean_balanced_shuffled-sorted seed 4 | Halfvarson | +0.351 [+0.289, +0.420] | [+0.216, +0.595] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 0 | HMP2 | +0.543 [+0.444, +0.642] | [+0.408, +0.666] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 0 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.255, +0.618] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | HMP2 | +0.545 [+0.442, +0.639] | [+0.417, +0.681] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.243, +0.617] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | HMP2 | +0.546 [+0.447, +0.639] | [+0.404, +0.677] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | Halfvarson | +0.412 [+0.348, +0.479] | [+0.249, +0.612] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | HMP2 | +0.557 [+0.457, +0.651] | [+0.419, +0.683] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | Halfvarson | +0.413 [+0.348, +0.482] | [+0.249, +0.619] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | HMP2 | +0.554 [+0.454, +0.646] | [+0.423, +0.670] | includes → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | Halfvarson | +0.410 [+0.344, +0.479] | [+0.252, +0.610] | below → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | HMP2 | +0.539 [+0.442, +0.636] | [+0.408, +0.668] | includes → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | Halfvarson | +0.416 [+0.350, +0.485] | [+0.249, +0.615] | below → includes |
| e5b | pope ensemble, epoch 1 | HMP2 | +0.653 [+0.550, +0.746] | [+0.458, +0.796] | above → includes |
| e5b | pope ensemble, epoch 50 | HMP2 | +0.473 [+0.386, +0.571] | [+0.353, +0.595] | includes → includes |
| e5b | pope epoch 5 − epoch 1 | HMP2 | -0.076 [-0.116, -0.033] | [-0.142, -0.004] | below → below |
| e5b | pope epoch 10 − epoch 1 | HMP2 | -0.123 [-0.188, -0.060] | [-0.218, -0.012] | below → below |
| e5b | pope epoch 20 − epoch 1 | HMP2 | -0.141 [-0.230, -0.045] | [-0.258, +0.015] | below → includes |
| e5b | pope epoch 50 − epoch 1 | HMP2 | -0.180 [-0.288, -0.073] | [-0.310, -0.007] | below → below |
| e5b | pope ensemble, epoch 1 | Halfvarson | +0.808 [+0.741, +0.867] | [+0.381, +0.904] | above → includes |
| e5b | pope ensemble, epoch 50 | Halfvarson | +0.777 [+0.708, +0.843] | [+0.340, +0.888] | above → includes |
| e5b | pope epoch 5 − epoch 1 | Halfvarson | -0.015 [-0.027, -0.003] | [-0.044, +0.017] | below → includes |
| e5b | pope epoch 10 − epoch 1 | Halfvarson | -0.043 [-0.064, -0.018] | [-0.094, +0.032] | below → includes |
| e5b | pope epoch 20 − epoch 1 | Halfvarson | -0.053 [-0.086, -0.018] | [-0.127, +0.066] | below → includes |
| e5b | pope epoch 50 − epoch 1 | Halfvarson | -0.030 [-0.056, -0.000] | [-0.102, +0.065] | below → includes |
| e5b | ce − pope, epoch 1 | HMP2 | -0.012 [-0.025, +0.001] | [-0.030, +0.007] | includes → includes |
| e5b | ce − pope, epoch 50 | HMP2 | -0.002 [-0.020, +0.016] | [-0.022, +0.025] | includes → includes |
| e5b | ce − pope, epoch 1 | Halfvarson | -0.016 [-0.024, -0.008] | [-0.044, -0.001] | below → below |
| e5b | ce − pope, epoch 50 | Halfvarson | +0.012 [-0.007, +0.030] | [-0.016, +0.050] | includes → includes |
| e5b | class_weight − pope, epoch 1 | HMP2 | -0.015 [-0.034, +0.004] | [-0.040, +0.003] | includes → includes |
| e5b | class_weight − pope, epoch 50 | HMP2 | +0.038 [-0.003, +0.079] | [-0.023, +0.086] | includes → includes |
| e5b | class_weight − pope, epoch 1 | Halfvarson | -0.002 [-0.009, +0.005] | [-0.015, +0.013] | includes → includes |
| e5b | class_weight − pope, epoch 50 | Halfvarson | -0.002 [-0.012, +0.008] | [-0.017, +0.013] | includes → includes |
| e5b | default_init − pope, epoch 1 | HMP2 | -0.023 [-0.038, -0.009] | [-0.047, -0.002] | below → below |
| e5b | default_init − pope, epoch 50 | HMP2 | -0.007 [-0.021, +0.009] | [-0.022, +0.013] | includes → includes |
| e5b | default_init − pope, epoch 1 | Halfvarson | -0.001 [-0.004, +0.003] | [-0.006, +0.005] | includes → includes |
| e5b | default_init − pope, epoch 50 | Halfvarson | +0.004 [-0.001, +0.010] | [-0.010, +0.014] | includes → includes |
| e5b | linear − pope, epoch 1 | HMP2 | -0.024 [-0.052, +0.006] | [-0.060, +0.025] | includes → includes |
| e5b | linear − pope, epoch 50 | HMP2 | +0.143 [+0.032, +0.247] | [+0.022, +0.252] | above → above |
| e5b | linear − pope, epoch 1 | Halfvarson | -0.042 [-0.061, -0.024] | [-0.062, -0.006] | below → below |
| e5b | linear − pope, epoch 50 | Halfvarson | -0.054 [-0.090, -0.021] | [-0.122, +0.054] | below → includes |
| e5b | no_dropout − pope, epoch 1 | HMP2 | -0.001 [-0.008, +0.007] | [-0.008, +0.010] | includes → includes |
| e5b | no_dropout − pope, epoch 50 | HMP2 | +0.021 [-0.028, +0.074] | [-0.034, +0.099] | includes → includes |
| e5b | no_dropout − pope, epoch 1 | Halfvarson | -0.004 [-0.008, -0.000] | [-0.014, +0.003] | below → includes |
| e5b | no_dropout − pope, epoch 50 | Halfvarson | -0.092 [-0.124, -0.058] | [-0.150, +0.019] | below → includes |
