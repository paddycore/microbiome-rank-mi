# Gate 1: genuine random initialisation

Pre-registration: `prereg/gates_v1.md`. Script: `src/g1_random_init.py`. Probe rows: E5's 2,761 pooled rows (2,000 AGP-IBD + HMP2 + Halfvarson); outer GroupKFold(5) by patient, α by inner GroupKFold(3).

**G1 verdict: A (architecture).**

## Verdict per target (CLS, layer 5; C2 = median of 5 seeds)

| target | r2_C1 | r2_C2_median | r2_C2_min | r2_C2_max | ratio | seeds_rising_mean_L0_L5 | seeds_rising_cls_L1_L5 | verdict |
|---|---|---|---|---|---|---|---|---|
| log_ntaxa | 0.977 | 0.842 | 0.834 | 0.853 | 0.862 | 5 | 5 | A (architecture) |
| log_depth | 0.850 | 0.797 | 0.786 | 0.799 | 0.938 | 5 | 5 | A (architecture) |
| log_depth_resid | 0.804 | 0.773 | 0.767 | 0.778 | 0.961 | 5 | 5 | A (architecture) |

Rise test: mean pooling layer 0 → 5 (pre-registered; layer-0 CLS is constant). CLS layer 1 → 5 shown for reference.

## R² by layer (pooled rows, median over seeds for C2–C4)


**log_ntaxa, cls**

| condition | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| C1 | -0.005 | 0.904 | 0.938 | 0.937 | 0.971 | 0.977 |
| C2 | -0.005 | 0.788 | 0.821 | 0.836 | 0.839 | 0.842 |
| C3 | -0.005 | 0.642 | 0.711 | 0.744 | 0.741 | 0.755 |
| C4 | -0.005 | 0.621 | 0.690 | 0.725 | 0.746 | 0.752 |
| C5 | 0.772 | nan | nan | nan | nan | nan |

**log_ntaxa, mean**

| condition | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| C1 | 0.878 | 0.907 | 0.920 | 0.923 | 0.958 | 0.971 |
| C2 | 0.777 | 0.808 | 0.807 | 0.808 | 0.809 | 0.810 |
| C3 | 0.640 | 0.723 | 0.716 | 0.708 | 0.717 | 0.715 |
| C4 | 0.607 | 0.698 | 0.691 | 0.701 | 0.706 | 0.699 |
| C5 | 0.772 | nan | nan | nan | nan | nan |

**log_depth, cls**

| condition | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| C1 | -0.043 | 0.799 | 0.835 | 0.836 | 0.846 | 0.850 |
| C2 | -0.043 | 0.755 | 0.786 | 0.792 | 0.796 | 0.797 |
| C3 | -0.043 | 0.661 | 0.704 | 0.717 | 0.711 | 0.723 |
| C4 | -0.043 | 0.653 | 0.707 | 0.711 | 0.708 | 0.717 |
| C5 | 0.745 | nan | nan | nan | nan | nan |

**log_depth, mean**

| condition | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| C1 | 0.763 | 0.821 | 0.839 | 0.841 | 0.843 | 0.848 |
| C2 | 0.745 | 0.765 | 0.769 | 0.762 | 0.764 | 0.767 |
| C3 | 0.660 | 0.721 | 0.713 | 0.720 | 0.720 | 0.718 |
| C4 | 0.653 | 0.714 | 0.705 | 0.718 | 0.717 | 0.712 |
| C5 | 0.745 | nan | nan | nan | nan | nan |

**log_depth_resid, cls**

| condition | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| C1 | -0.047 | 0.759 | 0.793 | 0.793 | 0.800 | 0.804 |
| C2 | -0.047 | 0.732 | 0.766 | 0.769 | 0.774 | 0.773 |
| C3 | -0.047 | 0.648 | 0.699 | 0.720 | 0.716 | 0.724 |
| C4 | -0.047 | 0.639 | 0.693 | 0.702 | 0.713 | 0.709 |
| C5 | 0.733 | nan | nan | nan | nan | nan |

**log_depth_resid, mean**

| condition | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| C1 | 0.732 | 0.792 | 0.798 | 0.799 | 0.806 | 0.807 |
| C2 | 0.730 | 0.766 | 0.766 | 0.762 | 0.765 | 0.773 |
| C3 | 0.651 | 0.721 | 0.711 | 0.721 | 0.724 | 0.728 |
| C4 | 0.642 | 0.712 | 0.705 | 0.715 | 0.712 | 0.702 |
| C5 | 0.733 | nan | nan | nan | nan | nan |

## Random-feature IBD baseline (LR C=0.1 on layer 5; median over seeds)

| condition | pooling | test_set | auroc_sample | auroc_patient |
|---|---|---|---|---|
| C1 | cls | AGP-IBD hold-out | 0.525 | 0.629 |
| C1 | cls | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.638 | 0.629 |
| C1 | cls | HMP2 | 0.496 | 0.540 |
| C1 | cls | Halfvarson | 0.591 | 0.559 |
| C1 | cls | RISK ileum | 0.421 | 0.421 |
| C1 | mean | AGP-IBD hold-out | 0.581 | 0.676 |
| C1 | mean | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.679 | 0.676 |
| C1 | mean | HMP2 | 0.549 | 0.579 |
| C1 | mean | Halfvarson | 0.484 | 0.416 |
| C1 | mean | RISK ileum | 0.434 | 0.434 |
| C2 | cls | AGP-IBD hold-out | 0.588 | 0.659 |
| C2 | cls | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.670 | 0.659 |
| C2 | cls | HMP2 | 0.602 | 0.627 |
| C2 | cls | Halfvarson | 0.443 | 0.409 |
| C2 | cls | RISK ileum | 0.432 | 0.432 |
| C2 | mean | AGP-IBD hold-out | 0.591 | 0.659 |
| C2 | mean | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.672 | 0.660 |
| C2 | mean | HMP2 | 0.614 | 0.641 |
| C2 | mean | Halfvarson | 0.406 | 0.374 |
| C2 | mean | RISK ileum | 0.431 | 0.431 |
| C3 | cls | AGP-IBD hold-out | 0.520 | 0.568 |
| C3 | cls | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.582 | 0.568 |
| C3 | cls | HMP2 | 0.599 | 0.597 |
| C3 | cls | Halfvarson | 0.626 | 0.632 |
| C3 | cls | RISK ileum | 0.536 | 0.536 |
| C3 | mean | AGP-IBD hold-out | 0.507 | 0.564 |
| C3 | mean | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.579 | 0.564 |
| C3 | mean | HMP2 | 0.562 | 0.582 |
| C3 | mean | Halfvarson | 0.588 | 0.613 |
| C3 | mean | RISK ileum | 0.538 | 0.538 |
| C4 | cls | AGP-IBD hold-out | 0.516 | 0.558 |
| C4 | cls | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.580 | 0.559 |
| C4 | cls | HMP2 | 0.629 | 0.606 |
| C4 | cls | Halfvarson | 0.522 | 0.535 |
| C4 | cls | RISK ileum | 0.549 | 0.549 |
| C4 | mean | AGP-IBD hold-out | 0.507 | 0.556 |
| C4 | mean | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.573 | 0.556 |
| C4 | mean | HMP2 | 0.635 | 0.610 |
| C4 | mean | Halfvarson | 0.501 | 0.508 |
| C4 | mean | RISK ileum | 0.553 | 0.553 |
| C5 | mean | AGP-IBD hold-out | 0.590 | 0.662 |
| C5 | mean | AGP-IBD hold-out excl. giant cluster (post hoc) | 0.674 | 0.662 |
| C5 | mean | HMP2 | 0.621 | 0.651 |
| C5 | mean | Halfvarson | 0.409 | 0.374 |
| C5 | mean | RISK ileum | 0.436 | 0.436 |

Secondary GloVe criterion (AGP hold-out, CLS L5, sample level): median C3 − median C2 = -0.068 → |gap| > 0.02: the table matters to a random model.

