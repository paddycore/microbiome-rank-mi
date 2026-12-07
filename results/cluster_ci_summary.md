# Subject-clustered bootstrap: re-check of cross-study CIs

_Generated 2026-12-08 01:10 by `src/cluster_recheck.py`._

1000 resamples of subjects with replacement (all of a drawn subject's samples kept), seed 0, percentile 95% CI; draws with one class are skipped. Sample-level column = the method used so far.

| Cohort | Samples | Subjects | Mean samples/subject | Max |
|---|---|---|---|---|
| Halfvarson | 564 | 118 | 4.78 | 11 |
| HMP2 | not re-checked: no subject table (data/subjects/hmp2_subjects.csv) | | | |

**26 of 108 verdicts change**; 73 sample-level CIs excluded the null, 49 still do. Median CI width ratio (subject / sample): 1.65.


## Verdicts that change

| Section | Comparison | Cohort | Estimate, sample CI | Subject CI | Verdict |
|---|---|---|---|---|---|
| e4 | pope_dropout − sorted | Halfvarson | -0.005 [-0.012, +0.000] | [-0.010, -0.000] | includes → below |
| e4 | top128 − sorted | Halfvarson | -0.045 [-0.091, -0.001] | [-0.133, +0.030] | below → includes |
| e4 | rand128 − top128 | Halfvarson | -0.056 [-0.105, -0.007] | [-0.128, +0.007] | below → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | Halfvarson | +0.650 [+0.572, +0.726] | [+0.497, +0.789] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | Halfvarson | +0.641 [+0.566, +0.716] | [+0.489, +0.768] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 3 | Halfvarson | +0.648 [+0.571, +0.724] | [+0.491, +0.777] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.604 [+0.534, +0.675] | [+0.480, +0.720] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.608 [+0.541, +0.673] | [+0.494, +0.716] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.606 [+0.537, +0.676] | [+0.488, +0.712] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.600 [+0.532, +0.668] | [+0.486, +0.720] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | Halfvarson | +0.613 [+0.548, +0.678] | [+0.497, +0.722] | above → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | Halfvarson | +0.428 [+0.371, +0.492] | [+0.331, +0.529] | below → includes |
| e4b | mean_None_shuffled-sorted seed 1 | Halfvarson | +0.433 [+0.374, +0.497] | [+0.339, +0.533] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.397 [+0.335, +0.464] | [+0.296, +0.503] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 2 | Halfvarson | +0.395 [+0.332, +0.461] | [+0.290, +0.502] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 0 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.302, +0.529] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.300, +0.527] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | Halfvarson | +0.412 [+0.348, +0.479] | [+0.299, +0.523] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | Halfvarson | +0.413 [+0.348, +0.482] | [+0.298, +0.526] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | Halfvarson | +0.410 [+0.344, +0.479] | [+0.298, +0.520] | below → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | Halfvarson | +0.416 [+0.350, +0.485] | [+0.303, +0.525] | below → includes |
| e5b | pope epoch 5 − epoch 1 | Halfvarson | -0.015 [-0.027, -0.003] | [-0.041, +0.005] | below → includes |
| e5b | pope epoch 20 − epoch 1 | Halfvarson | -0.053 [-0.086, -0.018] | [-0.128, +0.009] | below → includes |
| e5b | pope epoch 50 − epoch 1 | Halfvarson | -0.030 [-0.056, -0.000] | [-0.093, +0.022] | below → includes |
| e5b | linear − pope, epoch 50 | Halfvarson | -0.054 [-0.090, -0.021] | [-0.117, +0.007] | below → includes |
| e5b | no_dropout − pope, epoch 1 | Halfvarson | -0.004 [-0.008, -0.000] | [-0.010, +0.001] | below → includes |

## All comparisons

| Section | Comparison | Cohort | Estimate, sample CI | Subject CI | Verdict |
|---|---|---|---|---|---|
| repro | Pope's ensemble (sorted) | Halfvarson | +0.830 [+0.769, +0.886] | [+0.703, +0.922] | above → above |
| phase0 | pa − ra (RF balanced) | Halfvarson | +0.020 [-0.011, +0.052] | [-0.042, +0.078] | includes → includes |
| phase0 | rank_within − ra (RF balanced) | Halfvarson | -0.029 [-0.072, +0.012] | [-0.101, +0.032] | includes → includes |
| phase0 | clr − ra (RF balanced) | Halfvarson | -0.206 [-0.300, -0.110] | [-0.387, -0.028] | below → below |
| phase0 | rank_raw − ra (RF balanced) | Halfvarson | -0.019 [-0.065, +0.028] | [-0.096, +0.048] | includes → includes |
| phase0 | pa − ra (RF unweighted) | Halfvarson | +0.042 [-0.012, +0.096] | [-0.018, +0.110] | includes → includes |
| phase0 | rank_within − ra (RF unweighted) | Halfvarson | +0.005 [-0.050, +0.061] | [-0.061, +0.070] | includes → includes |
| phase0 | clr − ra (RF unweighted) | Halfvarson | +0.092 [+0.065, +0.122] | [+0.051, +0.132] | above → above |
| phase0 | rank_raw − ra (RF unweighted) | Halfvarson | +0.022 [-0.033, +0.077] | [-0.039, +0.082] | includes → includes |
| e4 | ties − sorted | Halfvarson | +0.000 [-0.001, +0.001] | [-0.000, +0.001] | includes → includes |
| e4 | shuffle − sorted | Halfvarson | -0.002 [-0.005, +0.001] | [-0.007, +0.003] | includes → includes |
| e4 | reverse − sorted | Halfvarson | -0.002 [-0.008, +0.004] | [-0.012, +0.005] | includes → includes |
| e4 | pope_dropout − sorted | Halfvarson | -0.005 [-0.012, +0.000] | [-0.010, -0.000] | includes → below |
| e4 | top16 − sorted | Halfvarson | -0.217 [-0.296, -0.132] | [-0.385, -0.081] | below → below |
| e4 | top32 − sorted | Halfvarson | -0.208 [-0.283, -0.134] | [-0.351, -0.091] | below → below |
| e4 | top64 − sorted | Halfvarson | -0.140 [-0.203, -0.080] | [-0.254, -0.029] | below → below |
| e4 | top128 − sorted | Halfvarson | -0.045 [-0.091, -0.001] | [-0.133, +0.030] | below → includes |
| e4 | top256 − sorted | Halfvarson | -0.005 [-0.029, +0.023] | [-0.035, +0.033] | includes → includes |
| e4 | rand16 − sorted | Halfvarson | -0.265 [-0.324, -0.203] | [-0.371, -0.146] | below → below |
| e4 | rand16 − top16 | Halfvarson | -0.048 [-0.126, +0.026] | [-0.167, +0.095] | includes → includes |
| e4 | rand32 − sorted | Halfvarson | -0.211 [-0.261, -0.155] | [-0.289, -0.127] | below → below |
| e4 | rand32 − top32 | Halfvarson | -0.002 [-0.072, +0.068] | [-0.082, +0.091] | includes → includes |
| e4 | rand64 − sorted | Halfvarson | -0.134 [-0.181, -0.080] | [-0.214, -0.061] | below → below |
| e4 | rand64 − top64 | Halfvarson | +0.006 [-0.052, +0.066] | [-0.079, +0.082] | includes → includes |
| e4 | rand128 − sorted | Halfvarson | -0.101 [-0.145, -0.055] | [-0.172, -0.036] | below → below |
| e4 | rand128 − top128 | Halfvarson | -0.056 [-0.105, -0.007] | [-0.128, +0.007] | below → includes |
| e4 | rand256 − sorted | Halfvarson | -0.016 [-0.044, +0.014] | [-0.056, +0.020] | includes → includes |
| e4 | rand256 − top256 | Halfvarson | -0.012 [-0.042, +0.016] | [-0.056, +0.026] | includes → includes |
| e4b | cls_None_shuffled-shuffled seed 0 | Halfvarson | +0.650 [+0.572, +0.726] | [+0.497, +0.789] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 1 | Halfvarson | +0.641 [+0.566, +0.716] | [+0.489, +0.768] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 2 | Halfvarson | +0.651 [+0.576, +0.727] | [+0.505, +0.775] | above → above |
| e4b | cls_None_shuffled-shuffled seed 3 | Halfvarson | +0.648 [+0.571, +0.724] | [+0.491, +0.777] | above → includes |
| e4b | cls_None_shuffled-shuffled seed 4 | Halfvarson | +0.655 [+0.580, +0.730] | [+0.506, +0.779] | above → above |
| e4b | cls_None_shuffled-sorted seed 0 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.512, +0.785] | above → above |
| e4b | cls_None_shuffled-sorted seed 1 | Halfvarson | +0.657 [+0.584, +0.730] | [+0.511, +0.778] | above → above |
| e4b | cls_None_shuffled-sorted seed 2 | Halfvarson | +0.663 [+0.590, +0.736] | [+0.528, +0.783] | above → above |
| e4b | cls_None_shuffled-sorted seed 3 | Halfvarson | +0.654 [+0.579, +0.729] | [+0.507, +0.776] | above → above |
| e4b | cls_None_shuffled-sorted seed 4 | Halfvarson | +0.657 [+0.581, +0.733] | [+0.514, +0.777] | above → above |
| e4b | cls_None_sorted-shuffled seed 0 | Halfvarson | +0.658 [+0.580, +0.733] | [+0.518, +0.786] | above → above |
| e4b | cls_None_sorted-shuffled seed 1 | Halfvarson | +0.657 [+0.583, +0.731] | [+0.514, +0.778] | above → above |
| e4b | cls_None_sorted-shuffled seed 2 | Halfvarson | +0.658 [+0.583, +0.732] | [+0.516, +0.779] | above → above |
| e4b | cls_None_sorted-shuffled seed 3 | Halfvarson | +0.665 [+0.588, +0.741] | [+0.525, +0.788] | above → above |
| e4b | cls_None_sorted-shuffled seed 4 | Halfvarson | +0.667 [+0.588, +0.740] | [+0.525, +0.789] | above → above |
| e4b | cls_None_sorted-sorted seed 0 | Halfvarson | +0.666 [+0.591, +0.739] | [+0.532, +0.781] | above → above |
| e4b | cls_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.604 [+0.534, +0.675] | [+0.480, +0.720] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.608 [+0.541, +0.673] | [+0.494, +0.716] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.613 [+0.549, +0.679] | [+0.501, +0.726] | above → above |
| e4b | cls_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.606 [+0.537, +0.676] | [+0.488, +0.712] | above → includes |
| e4b | cls_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.600 [+0.532, +0.668] | [+0.486, +0.720] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 0 | Halfvarson | +0.613 [+0.548, +0.678] | [+0.497, +0.722] | above → includes |
| e4b | cls_balanced_shuffled-sorted seed 1 | Halfvarson | +0.624 [+0.559, +0.687] | [+0.513, +0.727] | above → above |
| e4b | cls_balanced_shuffled-sorted seed 2 | Halfvarson | +0.629 [+0.565, +0.693] | [+0.522, +0.733] | above → above |
| e4b | cls_balanced_shuffled-sorted seed 3 | Halfvarson | +0.615 [+0.547, +0.681] | [+0.504, +0.718] | above → above |
| e4b | cls_balanced_shuffled-sorted seed 4 | Halfvarson | +0.607 [+0.542, +0.673] | [+0.500, +0.712] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 0 | Halfvarson | +0.634 [+0.567, +0.699] | [+0.528, +0.736] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 1 | Halfvarson | +0.635 [+0.570, +0.700] | [+0.531, +0.731] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 2 | Halfvarson | +0.631 [+0.565, +0.695] | [+0.525, +0.729] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 3 | Halfvarson | +0.642 [+0.575, +0.707] | [+0.535, +0.740] | above → above |
| e4b | cls_balanced_sorted-shuffled seed 4 | Halfvarson | +0.637 [+0.571, +0.700] | [+0.531, +0.737] | above → above |
| e4b | cls_balanced_sorted-sorted seed 0 | Halfvarson | +0.644 [+0.578, +0.705] | [+0.545, +0.737] | above → above |
| e4b | mean_None_shuffled-shuffled seed 0 | Halfvarson | +0.451 [+0.393, +0.516] | [+0.352, +0.551] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 1 | Halfvarson | +0.428 [+0.371, +0.492] | [+0.331, +0.529] | below → includes |
| e4b | mean_None_shuffled-shuffled seed 2 | Halfvarson | +0.473 [+0.411, +0.537] | [+0.375, +0.570] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 3 | Halfvarson | +0.449 [+0.389, +0.512] | [+0.354, +0.544] | includes → includes |
| e4b | mean_None_shuffled-shuffled seed 4 | Halfvarson | +0.435 [+0.377, +0.501] | [+0.343, +0.533] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 0 | Halfvarson | +0.453 [+0.394, +0.518] | [+0.356, +0.553] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 1 | Halfvarson | +0.433 [+0.374, +0.497] | [+0.339, +0.533] | below → includes |
| e4b | mean_None_shuffled-sorted seed 2 | Halfvarson | +0.470 [+0.408, +0.535] | [+0.371, +0.571] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 3 | Halfvarson | +0.449 [+0.388, +0.513] | [+0.354, +0.544] | includes → includes |
| e4b | mean_None_shuffled-sorted seed 4 | Halfvarson | +0.437 [+0.379, +0.503] | [+0.343, +0.538] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 0 | Halfvarson | +0.467 [+0.407, +0.535] | [+0.368, +0.570] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 1 | Halfvarson | +0.464 [+0.403, +0.532] | [+0.364, +0.567] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 2 | Halfvarson | +0.466 [+0.407, +0.534] | [+0.367, +0.566] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 3 | Halfvarson | +0.470 [+0.410, +0.536] | [+0.370, +0.568] | includes → includes |
| e4b | mean_None_sorted-shuffled seed 4 | Halfvarson | +0.465 [+0.405, +0.534] | [+0.369, +0.563] | includes → includes |
| e4b | mean_None_sorted-sorted seed 0 | Halfvarson | +0.470 [+0.410, +0.539] | [+0.370, +0.568] | includes → includes |
| e4b | mean_balanced_shuffled-shuffled seed 0 | Halfvarson | +0.355 [+0.295, +0.423] | [+0.252, +0.465] | below → below |
| e4b | mean_balanced_shuffled-shuffled seed 1 | Halfvarson | +0.339 [+0.280, +0.404] | [+0.231, +0.453] | below → below |
| e4b | mean_balanced_shuffled-shuffled seed 2 | Halfvarson | +0.397 [+0.335, +0.464] | [+0.296, +0.503] | below → includes |
| e4b | mean_balanced_shuffled-shuffled seed 3 | Halfvarson | +0.373 [+0.313, +0.438] | [+0.273, +0.482] | below → below |
| e4b | mean_balanced_shuffled-shuffled seed 4 | Halfvarson | +0.349 [+0.286, +0.416] | [+0.239, +0.468] | below → below |
| e4b | mean_balanced_shuffled-sorted seed 0 | Halfvarson | +0.355 [+0.295, +0.422] | [+0.248, +0.468] | below → below |
| e4b | mean_balanced_shuffled-sorted seed 1 | Halfvarson | +0.338 [+0.278, +0.402] | [+0.233, +0.451] | below → below |
| e4b | mean_balanced_shuffled-sorted seed 2 | Halfvarson | +0.395 [+0.332, +0.461] | [+0.290, +0.502] | below → includes |
| e4b | mean_balanced_shuffled-sorted seed 3 | Halfvarson | +0.374 [+0.315, +0.440] | [+0.275, +0.482] | below → below |
| e4b | mean_balanced_shuffled-sorted seed 4 | Halfvarson | +0.351 [+0.289, +0.420] | [+0.239, +0.473] | below → below |
| e4b | mean_balanced_sorted-shuffled seed 0 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.302, +0.529] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 1 | Halfvarson | +0.414 [+0.349, +0.484] | [+0.300, +0.527] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 2 | Halfvarson | +0.412 [+0.348, +0.479] | [+0.299, +0.523] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 3 | Halfvarson | +0.413 [+0.348, +0.482] | [+0.298, +0.526] | below → includes |
| e4b | mean_balanced_sorted-shuffled seed 4 | Halfvarson | +0.410 [+0.344, +0.479] | [+0.298, +0.520] | below → includes |
| e4b | mean_balanced_sorted-sorted seed 0 | Halfvarson | +0.416 [+0.350, +0.485] | [+0.303, +0.525] | below → includes |
| e5b | pope ensemble, epoch 1 | Halfvarson | +0.808 [+0.741, +0.867] | [+0.671, +0.910] | above → above |
| e5b | pope ensemble, epoch 50 | Halfvarson | +0.777 [+0.708, +0.843] | [+0.617, +0.884] | above → above |
| e5b | pope epoch 5 − epoch 1 | Halfvarson | -0.015 [-0.027, -0.003] | [-0.041, +0.005] | below → includes |
| e5b | pope epoch 10 − epoch 1 | Halfvarson | -0.043 [-0.064, -0.018] | [-0.095, -0.000] | below → below |
| e5b | pope epoch 20 − epoch 1 | Halfvarson | -0.053 [-0.086, -0.018] | [-0.128, +0.009] | below → includes |
| e5b | pope epoch 50 − epoch 1 | Halfvarson | -0.030 [-0.056, -0.000] | [-0.093, +0.022] | below → includes |
| e5b | ce − pope, epoch 1 | Halfvarson | -0.016 [-0.024, -0.008] | [-0.033, -0.004] | below → below |
| e5b | ce − pope, epoch 50 | Halfvarson | +0.012 [-0.007, +0.030] | [-0.011, +0.038] | includes → includes |
| e5b | class_weight − pope, epoch 1 | Halfvarson | -0.002 [-0.009, +0.005] | [-0.013, +0.010] | includes → includes |
| e5b | class_weight − pope, epoch 50 | Halfvarson | -0.002 [-0.012, +0.008] | [-0.011, +0.008] | includes → includes |
| e5b | default_init − pope, epoch 1 | Halfvarson | -0.001 [-0.004, +0.003] | [-0.005, +0.004] | includes → includes |
| e5b | default_init − pope, epoch 50 | Halfvarson | +0.004 [-0.001, +0.010] | [-0.004, +0.014] | includes → includes |
| e5b | linear − pope, epoch 1 | Halfvarson | -0.042 [-0.061, -0.024] | [-0.070, -0.018] | below → below |
| e5b | linear − pope, epoch 50 | Halfvarson | -0.054 [-0.090, -0.021] | [-0.117, +0.007] | below → includes |
| e5b | no_dropout − pope, epoch 1 | Halfvarson | -0.004 [-0.008, -0.000] | [-0.010, +0.001] | below → includes |
| e5b | no_dropout − pope, epoch 50 | Halfvarson | -0.092 [-0.124, -0.058] | [-0.164, -0.038] | below → below |
