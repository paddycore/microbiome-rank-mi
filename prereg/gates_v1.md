# Gate checks G0–G3: pre-registered criteria (prereg-v1)

Source: "Gate checks ก่อนเลือกทิศทางวิจัย Microbiome Transformer" (N. Sriboonruang, 14 Dec 2026). This file turns that
document into exact, runnable rules. It is committed and tagged `prereg-v1` **before any gate is run**; nothing below
changes after a result is seen. Every threshold is the document's proposed default.

**Status of rule 1 (advisor agreement): not yet met.** The thresholds were frozen as proposed, without the advisor's
review, so that an exploratory run could go ahead on a separate branch (`claude/project-thread-dumkvt`; `main` is
untouched). If the advisor changes any threshold, the change goes into `prereg-v2`, and both evaluations are reported.

Code: `src/gate_eval.py` (shared evaluation), `src/gates_common.py`, `src/g0_infra.py`, `src/g1_random_init.py`,
`src/g2_heads.py`, `src/g3_whitening.py`, `src/gates_report.py`. Parameters: `config.yaml`, section `gates`.
Tests: `src/test_gate_eval.py` (rule 2), `src/test_gates_smoke.py` (end-to-end on synthetic data).

## Known before freezing

A read-only inventory of the local data (no gate code run) found that
`5head5layer_epoch0_disc/pytorch_model.bin` is byte-identical to `5head5layer_epoch105_disc/pytorch_model.bin`
(file SHA-256 `21644aac…5182`). `config.yaml` uses the epoch-0 file as the "untrained" control `pre0` in E5, E5b, E7,
E8, E10 and E11. G0 item 1 is expected to fail on this; the fix is that no gate uses `pre0`, and G1 builds truly random
encoders instead.

## Definitions used by every gate

| Term | Definition |
|---|---|
| Pretrained | `pre120` = `5head5layer_epoch120_disc`, the checkpoint Pope's ensemble was fine-tuned from |
| IBD-adapted | Pope's 10 fine-tuned classifiers (`ensemble.zip`, `run1..run10`), bodies `ens1..ens10` |
| features | cached hidden states (`data/processed/features/e5_<model>_<cohort>.npz`, float16), layer-5 [CLS] for heads |
| AGP split | `StratifiedGroupKFold(5, shuffle=True, random_state=0)` over AGP-IBD by inferred subject; fold 0 = hold-out (≈20%), the rest = training rows |
| evaluation sets | HMP2 (primary), Halfvarson, RISK ileum, RISK rectum (secondary), AGP-IBD hold-out (in-domain) |
| patient-level AUROC | each patient scored by the mean of its samples' scores; AUROC over patients |
| CI | 95% percentile interval over 2,000 patient resamples (cluster bootstrap, seed 0); draws with one class are redrawn |

Patient IDs (G0 item 3; the document's open question "real IDs from David Lab or inferred IDs with sensitivity"):

| Cohort | ID type | Source |
|---|---|---|
| AGP-IBD | inferred | average-linkage clusters on 1 − Jaccard of taxa sets within each label, cut at t = 0.687 (the level at which Halfvarson gives its true 118 patients; `src/infer_clusters.py`'s method) |
| HMP2 | inferred | same method and level (`data/subjects/inferred/hmp2_subjects_calibrated.csv`, 81 clusters); Tataru & David's tables are offline |
| Halfvarson | real | Qiita 1629 `patientnumber`, 564/564 rows linked (`data/subjects/hv_subjects.csv`) |
| RISK | real | Qiita 1939 `host_subject_id` via E11's `results/e11_meta.csv`; each RISK set holds one sample per subject |

Sensitivity for inferred IDs: every G2/G3 D statistic is also reported at sample level (bootstrap still over patients).
RISK stool is not used (6 controls).

Read depth (open question "before or after rarefaction"): E5's definition, total reads of the full count matrix
(`data/processed/<cohort>_X.npy`), as shipped; nothing is rarefied. Seeds: 5 for G1, 10 for G2 and G3, as proposed.

## Rule 2: random-label checks before real runs

- `evaluate()` unit tests (`src/test_gate_eval.py`): noise scores give mean patient AUROC within 0.03 of 0.5 over 40
  synthetic cohorts, CIs cover 0.5 in ≥ 85% of 60 cohorts, agreement with `sklearn.roc_auc_score`, mixed-label patients raise.
- On every real evaluation set (G0 item 5): mean patient AUROC of noise scores over 1,000 draws within 0.02 of 0.5.
- G1: ridge on permuted targets must give R² ≤ ~0 (reported). G2: heads trained on permuted AGP labels (2 models × 3
  seeds) must score near 0.5 on the hold-out and HMP2 (reported).

## G0 — infrastructure

| Item | Pass rule |
|---|---|
| 1 hashes | SHA-256 of each checkpoint's state_dict (sorted keys; name, dtype, shape, bytes): all distinct. Table: checkpoint → file hash → state_dict hash → source |
| 2 premise of Idea A | parameter-by-parameter diff of `pre120` vs each of `ens1..ens10` (`electra.*` only): the tensors of all 5 transformer blocks (`encoder.layer.0–4`) are exactly equal in all 10; differing parameters are listed |
| 3 patient grouping | every cohort has a subject table (real or inferred, labelled); no subject with two labels; no AGP subject on both sides of the split; one sample per subject in each RISK set; no identical sample (same taxa and counts) in two cohorts |
| 4 cache = model | 20 random samples per (model, cohort) forwarded again (eval mode, Pope's input order), all 6 hidden states, [CLS] and mean: for every element \|fresh − cache\| ≤ 1e-4 + 2⁻¹⁰·\|cache\|. The cache is float16 (relative precision 2⁻¹¹), so a pure 1e-4 rule would fail on rounding alone; the raw max \|Δ\| is reported too |
| 5 evaluate() | unit tests pass and the rule-2 permutation check passes on every evaluation set |

G0 passes when every item passes. If item 1 fails only because of the known duplicate, the remedy (exclude `pre0`)
is applied and G1–G3 proceed. If item 2 fails, Idea A remains possible but its central puzzle is gone and the research
question has to be rewritten (document's rule); G2 and G3 still run.

## G1 — random init (H1: confounder amplification by depth is architectural)

Conditions: C1 trained (`pre120`, real GloVe, 1); C2 random encoder (`ElectraModel(config of pre120)`, its own
`_init_weights`; position/token-type embeddings, embedding LayerNorm and `embeddings_project` all re-drawn), real
GloVe, seeds 0–4; C3 the same random encoder as C2 per seed, GloVe rows permuted across taxa (one permutation per
seed, used for every cohort and split); C4 the same encoder, isotropic Gaussian taxa vectors whose mean squared norm
equals GloVe's; C5 no encoder, the mean of the sample's GloVe vectors (1).

Probe: ridge on standardised features, α ∈ logspace(−3, 5, 17) chosen by an inner GroupKFold(5) on each outer training
set; outer GroupKFold(5) by subject; pooled out-of-fold R². Rows: E5's probe rows (2,000 AGP-IBD rows drawn with
seed 0, all HMP2, all Halfvarson), so the numbers are comparable with the claim under test. Targets: log n_taxa (taxa
the model sees, ≤ 512), log read depth, and log depth residualised on log n_taxa (OLS with intercept). [CLS] and mean
pooling, hidden states 0–5. IBD baseline: logistic regression (standardised, class-balanced, C ∈ {1e-4 … 1} by inner
grouped CV) on layer-5 [CLS]; in-domain = out-of-fold over AGP-IBD (StratifiedGroupKFold(5) by subject), cross-study =
fit on all AGP-IBD; patient-level AUROC with CI. The C2 numbers are kept as the paper's random-feature baseline.

Verdict, per target, on [CLS] at layer 5 with the median over the C2 seeds:

| Result | Rule |
|---|---|
| A architectural | R²(C2) ≥ 0.8 × R²(C1) and R²(L5) > R²(L0) in ≥ 4 of 5 C2 seeds |
| B pretraining | R²(C2) ≤ 0.5 × R²(C1) |
| between | anything else (including ≥ 0.8× with fewer than 4 rising seeds) |
| undefined | R²(C1) ≤ 0 |

Overall G1 = A (or B) when log n_taxa and log depth both give A (or B); otherwise "mixed", reported per target.
Layer-0 [CLS] is the same vector for every sample, so "rising from layer 0" is automatic for [CLS]; the same rule on
mean pooling is reported as a pre-specified sensitivity analysis. Secondary: if the median in-domain patient AUROC of
C3 is within ±0.02 of C2, GloVe's biological meaning does not help a random model (says nothing about trained ones).

## G2 — E5b flip, multi-seed, patient level (H2)

Heads: E5b's Pope recipe unchanged (`config.yaml` e5b.pope: MLP head 200→200→2 with GELU, dropout 0.2, N(0, 0.02)
init, MSE on softmax, weighted sampler with replacement, SGD lr 0.01 momentum 0.9, batch 32), on the AGP training rows,
20 epochs, every epoch scored. `torch.manual_seed(s)` fixes init and batch order; the same s is used for both models.
Primary design: seed s ∈ 0–9 trains on `pre120` and on `ens{s+1}`. Sensitivity design: `ens1` for every seed.
Saved: every head's weights per epoch, and w_t = the mean over training rows of the input gradient of the logit margin
(logit_IBD − logit_ctrl), the head's effective linear direction (used in G3 part c).

Δ = patient-level AUROC(epoch 10) − AUROC(epoch 1) per seed; D = mean Δ(Pretrained) − mean Δ(IBD-adapted); CI from
patient resamples, the seed mean taken inside each resample. Verdict on HMP2, primary design, in this order:

| Result | Rule |
|---|---|
| full pass | CI excludes 0, D ≥ 0.10, Δ(Pretrained) > 0 in ≥ 8/10 seeds and Δ(IBD-adapted) < 0 in ≥ 8/10 |
| partial pass | CI excludes 0, not a full pass (e.g. both fall at different rates, or D < 0.10) |
| inconclusive | CI includes 0 and its half-width exceeds 0.15 |
| fail | CI includes 0, half-width ≤ 0.15 |

Halfvarson and the RISK sets are secondary: if HMP2 passes but none of them has D > 0 with a CI excluding 0, the
effect is reported as cohort-specific (limitation).

## G3 — whitening (H3: D is explained by feature scale or spectrum)

Part a (always): on AGP training features of `pre120` and each `ens` body: mean norm, covariance eigenvalues,
participation ratio (Σλ)²/Σλ², the PC best aligned with Δμ_train (IBD − control class means) and the share of
‖Δμ_train‖² in the top 10 PCs, and cos(Δμ_train, Δμ_set) for each test set.

Part b (only when G2 is a full or partial pass): G2's heads (primary design, same seeds) retrained on transformed
features, each transform fitted on the training rows only: T0 raw (G2's runs); T1 centre, then one scalar so the
mean norm is √d; T2 per-dimension z-score; T3 ZCA, covariance → identity with ε = 1e-3 × mean eigenvalue.
Validity: if the mean patient AUROC on the AGP hold-out at epoch 10 (over all 20 heads) under T3 is more than 0.05
below T0, T3 is inconclusive and these are tried in order, the first valid one being used: ε × 10, ε × 100, T3pca
(whiten the top-k PCs that explain 95% of the variance; the remaining PCs get the k-th PC's gain, so the map stays
invertible).

Verdict on HMP2, relative to D_raw (T0), in this order:

| Result | Rule |
|---|---|
| 1 scale | D_T1 ≤ 0.3 × D_raw and CI(D_T1) includes 0 |
| 2 spectral | not 1, D_T3 ≤ 0.3 × D_raw and CI(D_T3) includes 0 |
| 3 still a puzzle | D_T3 > 0.5 × D_raw and CI(D_T3) excludes 0 |
| borderline | 0.3 × D_raw < D_T3 ≤ 0.5 × D_raw: report both mechanisms |
| unclassified | any other case, reported with the ratios and CIs |

Part c (with b): L2 logistic regression (class-balanced, no scaler) on the raw training features of each body, C ∈
logspace(−5, 2, 36); each epoch's w_t is matched to the C with the highest cos(w_t, w_C). If the median over seeds of
that maximum is ≥ 0.9 at every epoch up to 10, for both models, early stopping ≈ ridge on these data, which supports
recommending a fixed L2 penalty instead of a 1-epoch stopping rule.

## Decision table (from the source document)

| G2 | G3 | Paper's axis | Next work | Venue |
|---|---|---|---|---|
| pass | 1 scale | Audit: feature norm acts as an effective learning rate | component swap (GPT A1) | workshop |
| pass | 2 spectral | Audit + mechanism: fine-tuning changes the spectrum, early stopping is a spectral regulariser | Gemini module B + GPT A1 | TMLR |
| pass | 3 puzzle | Mechanism (GPT Idea A), high risk, high reward | A1 → subspace analysis (Idea B) → activation patching | TMLR or MI workshop |
| partial | as G3 | as above, but the question becomes "rate of decay" | as G3's row | as G3's row |
| fail | part a only | Gemini-style audit: fragility of the stopping point + E10/E11 + G1's random baseline | modules B + C | workshop, or PLOS CB |

G1 fits every row: result A becomes a probing-control section; result B means correcting the pre0 conclusion openly.
