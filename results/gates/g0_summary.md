# Gate 0: infrastructure

Pre-registration: `prereg/gates_v1.md`. Scripts: `src/g0_infra.py`, `src/gate_ids.py`, `src/test_gate_common.py`.

| Item | Check | Result |
|---|---|---|
| 1 | 19 state_dict SHA-256 all different | FAIL as specified; PASS after the pre-specified remedy: duplicates pretrained epoch0, pretrained epoch105 |
| 2 | encoder.layer.0–4 identical, pre120 vs ens1..ens10 | PASS (80 block tensors × 10 bodies) |
| 3 | patient tables, labels constant, no AGP split leak | PASS (patients on both sides: 0) |
| 4 | cache = model (20 samples × 4 cohorts × 12 models + E4b) | PASS (largest raw |diff| 1.94e-03) |
| 5 | evaluate() unit tests | PASS (6 passed in 1.79s) |

**Gate 0: PASS (after the pre-specified remedy for item 1).**

## 1. Checkpoint hashes

| Checkpoint | Source | state_dict SHA-256 | Duplicate of |
|---|---|---|---|
| pretrained epoch0 | Dryad pretrainedmodels.zip | `83f18c0165e0a32b…` | pretrained epoch105 |
| pretrained epoch15 | Dryad pretrainedmodels.zip | `d152cb5966e20797…` | — |
| pretrained epoch30 | Dryad pretrainedmodels.zip | `c09cf3186dcbd636…` | — |
| pretrained epoch45 | Dryad pretrainedmodels.zip | `86fac62a8a254d75…` | — |
| pretrained epoch60 | Dryad pretrainedmodels.zip | `05296f7288bc8a1e…` | — |
| pretrained epoch75 | Dryad pretrainedmodels.zip | `4c1768c4980cb08d…` | — |
| pretrained epoch90 | Dryad pretrainedmodels.zip | `631e5cddd42d483c…` | — |
| pretrained epoch105 | Dryad pretrainedmodels.zip | `83f18c0165e0a32b…` | pretrained epoch0 |
| pretrained epoch120 | Dryad pretrainedmodels.zip | `85640ea788610877…` | — |
| ensemble run1 | Dryad ensemble.zip | `b1b536848503e511…` | — |
| ensemble run2 | Dryad ensemble.zip | `a03a59388d3559ee…` | — |
| ensemble run3 | Dryad ensemble.zip | `3177a99006e311ca…` | — |
| ensemble run4 | Dryad ensemble.zip | `e4bfb4c02e1a5e87…` | — |
| ensemble run5 | Dryad ensemble.zip | `06a22a5ec23f3cdf…` | — |
| ensemble run6 | Dryad ensemble.zip | `24a8ac98f1b5f489…` | — |
| ensemble run7 | Dryad ensemble.zip | `d0149aac1943c8d1…` | — |
| ensemble run8 | Dryad ensemble.zip | `dc04c91ef05dc56e…` | — |
| ensemble run9 | Dryad ensemble.zip | `4b1561c4ccc9da18…` | — |
| ensemble run10 | Dryad ensemble.zip | `35147047547adbdf…` | — |

Where the duplicated file sits (L2 distance between bodies, word embeddings excluded):

| | epoch0 | epoch15 | epoch30 | epoch45 | epoch60 | epoch75 | epoch90 | epoch105 | epoch120 | LN std |
|---|---|---|---|---|---|---|---|---|---|---|
| epoch0 | 0.00 | 12.46 | 11.35 | 9.01 | 6.47 | 4.22 | 2.27 | 0.00 | 2.08 | 0.0247 |
| epoch15 | 12.46 | 0.00 | 4.41 | 7.38 | 9.21 | 10.53 | 11.56 | 12.46 | 13.31 | 0.0068 |
| epoch30 | 11.35 | 4.41 | 0.00 | 5.49 | 7.76 | 9.26 | 10.38 | 11.35 | 12.24 | 0.0099 |
| epoch45 | 9.01 | 7.38 | 5.49 | 0.00 | 4.44 | 6.46 | 7.87 | 9.01 | 10.04 | 0.0148 |
| epoch60 | 6.47 | 9.21 | 7.76 | 4.44 | 0.00 | 3.30 | 5.08 | 6.47 | 7.67 | 0.0188 |
| epoch75 | 4.22 | 10.53 | 9.26 | 6.46 | 3.30 | 0.00 | 2.64 | 4.22 | 5.59 | 0.0210 |
| epoch90 | 2.27 | 11.56 | 10.38 | 7.87 | 5.08 | 2.64 | 0.00 | 2.27 | 3.76 | 0.0227 |
| epoch105 | 0.00 | 12.46 | 11.35 | 9.01 | 6.47 | 4.22 | 2.27 | 0.00 | 2.08 | 0.0247 |
| epoch120 | 2.08 | 13.31 | 12.24 | 10.04 | 7.67 | 5.59 | 3.76 | 2.08 | 0.00 | 0.0261 |

The shared file is 2.27 from epoch 90 and 2.08 from epoch 120 but 12.5 from epoch 15, and its LayerNorm spread falls between epochs 90 and 120: it is the genuine epoch-105 checkpoint. `epoch0` is a mislabelled copy; no untrained checkpoint was distributed. Remedy (pre-specified): `pre0` is retired as a control; G1's C2 is the genuine random initialisation.

## 2. Which parameters fine-tuning changed (pre120 vs IBD-adapted bodies)

| Parameter | Bodies differing | Relative RMS diff, median [min, max] |
|---|---|---|
| `electra.embeddings.LayerNorm.bias` | 10/10 | 0.052 [0.034, 0.070] |
| `electra.embeddings.LayerNorm.weight` | 10/10 | 0.010 [0.009, 0.012] |
| `electra.embeddings.position_embeddings.weight` | 10/10 | 0.021 [0.016, 0.027] |
| `electra.embeddings.token_type_embeddings.weight` | 10/10 | 0.078 [0.043, 0.098] |
| `electra.embeddings_project.bias` | 10/10 | 0.032 [0.025, 0.043] |
| `electra.embeddings_project.weight` | 10/10 | 0.147 [0.131, 0.183] |

Every other `electra.*` tensor, including all of `encoder.layer.0`–`4`, is bit-identical in all 10 bodies.

## 3. Patient tables

| cohort | id_source | samples | patients | max_samples_per_patient | mean_samples_per_patient | labels_constant_within_patient |
|---|---|---|---|---|---|---|
| agp_ibd | inferred (t=0.687) | 8571 | 6039 | 519 | 1.420 | True |
| hmp2 | inferred (calibrated t=0.687) | 197 | 81 | 12 | 2.430 | True |
| hv | real (Qiita 1629) | 564 | 118 | 11 | 4.780 | True |
| risk | real (Qiita 1939 host_subject_id) | 1357 | 985 | 16 | 1.380 | True |
| agp_ibd split 80/20 | inferred | 6856 / 1715 | 4910 / 1129 | IBD 348 / 87 | nan | patients on both sides: 0 |

## 4. Cache vs model

Worst row per cache file (float16 caches: tolerance 1e-4 + one float16 ulp of the cached value).

| cache | dtype | max_abs_diff | ok |
|---|---|---|---|
| e4b_agp_ibd_sorted | float32 | 0.00e+00 | True |
| e4b_hmp2_sorted | float32 | 0.00e+00 | True |
| e4b_hv_sorted | float32 | 0.00e+00 | True |
| e5_ens10_agp_ibd | float16 | 9.76e-04 | True |
| e5_ens10_hmp2 | float16 | 9.74e-04 | True |
| e5_ens10_hv | float16 | 9.75e-04 | True |
| e5_ens10_risk | float16 | 9.76e-04 | True |
| e5_ens1_agp_ibd | float16 | 1.89e-03 | True |
| e5_ens1_hmp2 | float16 | 1.84e-03 | True |
| e5_ens1_hv | float16 | 1.91e-03 | True |
| e5_ens1_risk | float16 | 1.80e-03 | True |
| e5_ens2_agp_ibd | float16 | 1.70e-03 | True |
| e5_ens2_hmp2 | float16 | 1.93e-03 | True |
| e5_ens2_hv | float16 | 1.70e-03 | True |
| e5_ens2_risk | float16 | 1.91e-03 | True |
| e5_ens3_agp_ibd | float16 | 1.89e-03 | True |
| e5_ens3_hmp2 | float16 | 1.92e-03 | True |
| e5_ens3_hv | float16 | 1.86e-03 | True |
| e5_ens3_risk | float16 | 1.91e-03 | True |
| e5_ens4_agp_ibd | float16 | 9.76e-04 | True |
| e5_ens4_hmp2 | float16 | 9.76e-04 | True |
| e5_ens4_hv | float16 | 9.76e-04 | True |
| e5_ens4_risk | float16 | 9.76e-04 | True |
| e5_ens5_agp_ibd | float16 | 9.76e-04 | True |
| e5_ens5_hmp2 | float16 | 9.76e-04 | True |
| e5_ens5_hv | float16 | 9.74e-04 | True |
| e5_ens5_risk | float16 | 9.70e-04 | True |
| e5_ens6_agp_ibd | float16 | 1.90e-03 | True |
| e5_ens6_hmp2 | float16 | 1.88e-03 | True |
| e5_ens6_hv | float16 | 1.94e-03 | True |
| e5_ens6_risk | float16 | 1.86e-03 | True |
| e5_ens7_agp_ibd | float16 | 9.77e-04 | True |
| e5_ens7_hmp2 | float16 | 9.76e-04 | True |
| e5_ens7_hv | float16 | 9.76e-04 | True |
| e5_ens7_risk | float16 | 9.75e-04 | True |
| e5_ens8_agp_ibd | float16 | 1.83e-03 | True |
| e5_ens8_hmp2 | float16 | 1.92e-03 | True |
| e5_ens8_hv | float16 | 1.89e-03 | True |
| e5_ens8_risk | float16 | 1.83e-03 | True |
| e5_ens9_agp_ibd | float16 | 9.76e-04 | True |
| e5_ens9_hmp2 | float16 | 9.75e-04 | True |
| e5_ens9_hv | float16 | 9.76e-04 | True |
| e5_ens9_risk | float16 | 9.76e-04 | True |
| e5_pre0_agp_ibd | float16 | 1.70e-03 | True |
| e5_pre0_hmp2 | float16 | 1.91e-03 | True |
| e5_pre0_hv | float16 | 1.48e-03 | True |
| e5_pre0_risk | float16 | 1.77e-03 | True |
| e5_pre120_agp_ibd | float16 | 1.88e-03 | True |
| e5_pre120_hmp2 | float16 | 1.89e-03 | True |
| e5_pre120_hv | float16 | 1.91e-03 | True |
| e5_pre120_risk | float16 | 1.93e-03 | True |
