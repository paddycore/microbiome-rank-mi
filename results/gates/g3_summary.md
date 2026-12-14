# Gate 3: geometry, whitening, ridge path

Pre-registration: `prereg/gates_v1.md`. Script: `src/g3_geometry.py`.

Scope: G2 (HMP2) verdict = **inconclusive (CI half-width > 0.15)** → only part a is pre-registered for this outcome (parts b and c are conditional on a full or partial G2 pass).

## Part a: geometry of the AGP 80% layer-5 [CLS] features

| body | mean_norm | centered_mean_norm | total_variance | lambda1_share | participation_ratio | dmu_norm | dmu_best_pc | dmu_best_pc_cos | dmu_share_top10 | dmu_rayleigh_rank | cos_dmu_train_hmp2 | cos_dmu_train_hv | cos_dmu_train_risk_ileum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pretrained (pre120) | 14.865 | 4.103 | 18.304 | 0.239 | 8.245 | 1.159 | 8.000 | 0.526 | 0.705 | 6.000 | 0.036 | 0.153 | -0.188 |
| IBD-adapted (median of 10) | 14.853 | 4.919 | 26.875 | 0.455 | 4.059 | 3.416 | 1.000 | 0.865 | 0.973 | 2.000 | 0.358 | 0.593 | 0.612 |

Per body: `g3a_geometry.csv`. Δμ = IBD mean − control mean; test-cohort Δμ uses patient means. `dmu_rayleigh_rank` = how many eigenvalues are ≥ Δμᵀ Σ Δμ / ‖Δμ‖² (+1).

## EXPLORATORY (outside prereg v1): Part b: transforms

Run although G2 (HMP2) was not a full or partial pass, because RISK ileum (real IDs) was a full pass. Not a pre-registered result; the verdict rule is applied to both cohorts for information.

Verdict by the G3 rule: **HMP2: 2 Spectral**; **RISK ileum: Borderline**.

In-domain validity (AGP hold-out AUROC at epoch 10, T0 − T3): Pretrained -0.027, IBD-adapted -0.036 (limit 0.05).

| transform | set | D | ci_lo | ci_hi | delta_pre_mean | delta_ibd_mean | verdict |
|---|---|---|---|---|---|---|---|
| T0 | HMP2 | 0.141 | -0.095 | 0.350 | 0.114 | -0.028 | inconclusive (CI half-width > 0.15) |
| T0 | Halfvarson | 0.042 | -0.073 | 0.166 | -0.071 | -0.113 | fail |
| T0 | RISK ileum | 0.155 | 0.090 | 0.218 | 0.129 | -0.025 | full pass |
| T1 | HMP2 | 0.084 | -0.086 | 0.240 | 0.122 | 0.038 | inconclusive (CI half-width > 0.15) |
| T1 | Halfvarson | 0.013 | -0.098 | 0.126 | -0.010 | -0.023 | fail |
| T1 | RISK ileum | 0.126 | 0.071 | 0.181 | 0.084 | -0.041 | full pass |
| T2 | HMP2 | 0.014 | -0.060 | 0.087 | -0.021 | -0.035 | fail |
| T2 | Halfvarson | -0.059 | -0.170 | 0.050 | -0.276 | -0.217 | fail |
| T2 | RISK ileum | 0.033 | -0.000 | 0.069 | 0.021 | -0.013 | fail |
| T3 | HMP2 | 0.022 | -0.059 | 0.112 | -0.019 | -0.042 | fail |
| T3 | Halfvarson | -0.039 | -0.183 | 0.117 | -0.133 | -0.094 | fail |
| T3 | RISK ileum | 0.037 | 0.004 | 0.071 | 0.022 | -0.014 | partial |

## EXPLORATORY (outside prereg v1): Part c: early stopping vs the L2 path

Median over seeds (and bodies for IBD-adapted) of max cos(w_t, w_C):

| group | epoch | median_max_cos | median_best_C |
|---|---|---|---|
| IBD-adapted | 1 | 0.886 | 0.000 |
| IBD-adapted | 2 | 0.891 | 0.001 |
| IBD-adapted | 3 | 0.887 | 0.001 |
| IBD-adapted | 4 | 0.876 | 0.002 |
| IBD-adapted | 5 | 0.870 | 0.002 |
| IBD-adapted | 6 | 0.865 | 0.002 |
| IBD-adapted | 7 | 0.856 | 0.002 |
| IBD-adapted | 8 | 0.844 | 0.002 |
| IBD-adapted | 9 | 0.834 | 0.003 |
| IBD-adapted | 10 | 0.822 | 0.003 |
| IBD-adapted | 11 | 0.823 | 0.003 |
| IBD-adapted | 12 | 0.816 | 0.003 |
| IBD-adapted | 13 | 0.803 | 0.003 |
| IBD-adapted | 14 | 0.799 | 0.003 |
| IBD-adapted | 15 | 0.788 | 0.003 |
| IBD-adapted | 16 | 0.781 | 0.003 |
| IBD-adapted | 17 | 0.775 | 0.003 |
| IBD-adapted | 18 | 0.767 | 0.003 |
| IBD-adapted | 19 | 0.757 | 0.003 |
| IBD-adapted | 20 | 0.749 | 0.003 |
| Pretrained | 1 | 0.890 | 0.000 |
| Pretrained | 2 | 0.887 | 0.001 |
| Pretrained | 3 | 0.865 | 0.002 |
| Pretrained | 4 | 0.845 | 0.002 |
| Pretrained | 5 | 0.814 | 0.003 |
| Pretrained | 6 | 0.786 | 0.003 |
| Pretrained | 7 | 0.795 | 0.003 |
| Pretrained | 8 | 0.799 | 0.003 |
| Pretrained | 9 | 0.750 | 0.006 |
| Pretrained | 10 | 0.741 | 0.006 |
| Pretrained | 11 | 0.760 | 0.006 |
| Pretrained | 12 | 0.733 | 0.006 |
| Pretrained | 13 | 0.725 | 0.006 |
| Pretrained | 14 | 0.706 | 0.006 |
| Pretrained | 15 | 0.699 | 0.006 |
| Pretrained | 16 | 0.718 | 0.006 |
| Pretrained | 17 | 0.691 | 0.010 |
| Pretrained | 18 | 0.678 | 0.008 |
| Pretrained | 19 | 0.686 | 0.010 |
| Pretrained | 20 | 0.677 | 0.010 |

max cos ≥ 0.9 at every epoch 1–10: Pretrained: no, IBD-adapted: no
