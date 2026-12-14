# Gate 2: E5b's epoch-1 → epoch-10 flip, 10 seeds, patient level

Pre-registration: `prereg/gates_v1.md`. Script: `src/g2_heads.py`. D = mean Δ(Pretrained) − mean Δ(IBD-adapted), Δ = patient-level AUROC(epoch 10) − AUROC(epoch 1); 95% CI from 2,000 patient-cluster resamples.

**G2 verdict (HMP2, primary): inconclusive (CI half-width > 0.15).** D = +0.141 [-0.095, +0.350]; Δ(Pretrained) +0.114 (> 0 in 10/10 seeds), Δ(IBD-adapted) -0.028 (< 0 in 10/10 seeds).

## D per cohort

| set | ids | patients | D | ci_lo | ci_hi | ci_half | delta_pre_mean | delta_ibd_mean | pre_up_seeds | ibd_down_seeds | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AGP-IBD hold-out | primary | 1129 | 0.011 | -0.038 | 0.063 | 0.050 | 0.028 | 0.018 | 9 | 0 | fail |
| HMP2 | primary | 81 | 0.141 | -0.095 | 0.350 | 0.222 | 0.114 | -0.028 | 10 | 10 | inconclusive (CI half-width > 0.15) |
| Halfvarson | primary | 118 | 0.042 | -0.073 | 0.166 | 0.120 | -0.071 | -0.113 | 2 | 10 | fail |
| RISK ileum | primary | 465 | 0.155 | 0.090 | 0.218 | 0.064 | 0.129 | -0.025 | 10 | 10 | full pass |
| HMP2 | coarse70 | 75 | 0.162 | -0.083 | 0.386 | 0.234 | 0.133 | -0.029 | 10 | 10 | inconclusive (CI half-width > 0.15) |
| HMP2 | sample | 197 | 0.286 | 0.152 | 0.406 | 0.127 | 0.197 | -0.089 | 10 | 10 | full pass |

## Each IBD-adapted body alone (mean Δ over seeds, patient level)

| group | AGP-IBD hold-out | HMP2 | Halfvarson | RISK ileum |
|---|---|---|---|---|
| ens1 | 0.026 | -0.066 | -0.149 | 0.012 |
| ens10 | 0.013 | -0.010 | -0.132 | -0.039 |
| ens2 | 0.006 | -0.051 | -0.076 | -0.011 |
| ens3 | 0.005 | 0.001 | -0.151 | -0.056 |
| ens4 | 0.032 | 0.003 | -0.136 | -0.065 |
| ens5 | 0.005 | 0.001 | -0.103 | -0.032 |
| ens6 | 0.015 | -0.042 | -0.109 | -0.012 |
| ens7 | 0.041 | -0.008 | 0.123 | -0.001 |
| ens8 | 0.010 | -0.020 | -0.178 | -0.027 |
| ens9 | 0.032 | -0.053 | -0.150 | -0.034 |

## AUROC at epochs 0, 1, 5, 10, 20 (patient level, mean over seeds)

| set | group | ep0 | ep1 | ep5 | ep10 | ep20 |
|---|---|---|---|---|---|---|
| AGP-IBD hold-out | IBD-adapted | 0.499 | 0.606 | 0.619 | 0.624 | 0.634 |
| AGP-IBD hold-out | Pretrained | 0.462 | 0.565 | 0.597 | 0.593 | 0.602 |
| HMP2 | IBD-adapted | 0.538 | 0.617 | 0.610 | 0.589 | 0.567 |
| HMP2 | Pretrained | 0.489 | 0.572 | 0.670 | 0.686 | 0.668 |
| Halfvarson | IBD-adapted | 0.649 | 0.873 | 0.817 | 0.760 | 0.723 |
| Halfvarson | Pretrained | 0.480 | 0.794 | 0.768 | 0.723 | 0.683 |
| RISK ileum | IBD-adapted | 0.503 | 0.585 | 0.568 | 0.560 | 0.548 |
| RISK ileum | Pretrained | 0.521 | 0.420 | 0.539 | 0.549 | 0.543 |

![AUROC by epoch](g2_auroc_by_epoch.png)

