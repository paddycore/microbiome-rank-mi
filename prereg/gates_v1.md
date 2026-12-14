# Pre-registration v1: gate checks G0–G3

Source of every threshold: the plan "Gate checks ก่อนเลือกทิศทางวิจัย Microbiome Transformer" (Nonthapat
Sriboonruang, 14 Dec 2026). The thresholds below are copied from it unchanged. This file adds only the operational
details the plan leaves open (which rows, which IDs, how ties in the rules are broken), fixed **before any gate is
run**. It is committed and pushed before the first gate script exists on the branch.

**Status: exploratory dry run.** The plan asks for the thresholds to be agreed with the advisor before running.
That has not happened yet. If the advisor changes any number, the gates are re-run under `prereg/gates_v2.md` and
both runs are reported; nothing here is edited after results exist.

Branch `claude/project-thread-ddhgs6` (main is not touched). Big outputs go to `data/gates/` (git-ignored); tables,
figures and summaries go to `results/gates/`.

## What the analyst already knew when writing this (disclosure)

1. `5head5layer_epoch0_disc/pytorch_model.bin` is byte-identical to `5head5layer_epoch105_disc` (SHA-256
   21644aac…0acc5182). Its parameters lie between epoch 90 (L2 distance 2.27) and epoch 120 (2.08) on the
   pretraining trajectory, and far from epoch 15 (12.5), so the file is the real epoch-105 checkpoint and "epoch0"
   is a mislabelled copy. No untrained checkpoint was distributed.
2. E5b (5 seeds, sample level, stratified random 80/20 split): on HMP2, AUROC(epoch 10) − AUROC(epoch 1) is about
   +0.19 for heads on `pre120` and about −0.12 for the 10-body ensemble. G2 is therefore a replication of a result
   that is already known.
3. E5 confounder R² tables (pooled rows, StratifiedKFold, Ridge α = 1): R² 0.79–0.94 for `pre0`, `pre120`, ensemble.
4. While taking the inventory, a few E11 lines (RISK AUROC per epoch for `pre0` heads) were seen in grep output.

## Names

| Name in the plan | Name in code | What it is |
|---|---|---|
| Pretrained | `pre120` | `pretrainedmodels/5head5layer_epoch120_disc`: the checkpoint the ensemble was fine-tuned from |
| IBD-adapted | `ens1`..`ens10` | bodies (`.electra`) of Pope's 10 fine-tuned classifiers, `ensemble/run{1..10}_epoch0_disc` |
| (retired) | `pre0` | `5head5layer_epoch0_disc` = epoch 105 (item 1 above). Not used as an untrained control any more |
| Random | `rand<s>` | a fresh `ElectraModel(config)` with HF `_init_weights`, seed s (G1) |

In G2/G3 the IBD-adapted model is scored the way E5b scored "ensemble": for each seed, one head per body
(10 heads), P(IBD) averaged over the 10. Per-body results are reported as secondary.

## Patient IDs (G0 item 3)

One table per cohort, `data/subjects/gates/<cohort>_patients.csv`: `row, patient_id, id_source, label`.

| Cohort | Source | id_source |
|---|---|---|
| Halfvarson | `data/subjects/hv_subjects.csv` (Qiita 1629 link, 118 patients) | real |
| RISK | `host_subject_id` from Qiita 1939 sample information (via `results/e11_meta.csv`) | real |
| HMP2 | `data/subjects/inferred/hmp2_subjects_calibrated.csv` (taxa-Jaccard clusters, t = 0.687, 81 clusters) | inferred |
| AGP-IBD | new: same method and the same threshold t = 0.687 (average linkage on 1 − Jaccard of the top-512 taxa sets, within each label) | inferred |

Every analysis that needs a "patient" uses these tables. A patient whose samples carry two labels is an error.
HMP2 sensitivity: the `coarse70` clusters and no grouping (each sample its own patient).

AGP split (used by G1's IBD baseline, G2 and G3): `StratifiedGroupKFold(n_splits=5, shuffle=True,
random_state=0)` on the AGP labels grouped by the inferred AGP patients; fold 0 is the hold-out (about 20%), the
rest is training. Pope's shipped split is not used: Phase 0 found it batch-shifted (an RF separates its two parts
with AUROC 0.935), so it is not an in-domain hold-out.

## evaluate() (G0 item 5)

`evaluate(scores, labels, patient_ids, n_boot=2000, seed=0)` returns sample-level AUROC, patient-level AUROC
(score of a patient = mean score of its samples; label of a patient = the label of its samples) and a 95% percentile
CI for each from a cluster bootstrap that resamples patients with replacement 2,000 times (all of a drawn patient's
samples kept for the sample-level CI). Resamples with one class only are skipped. Unit tests must pass before any
gate runs: random labels give AUROC near 0.5 (n = 4,000: within 0.5 ± 0.03) with a CI covering 0.5; perfect scores
give 1; patient aggregation and the bootstrap's handling of repeated patients are checked on hand-made data.

## G0 — infrastructure

1. SHA-256 of every `state_dict` (keys sorted; key name, dtype, shape and raw bytes hashed) for the 9 pretrained and
   10 ensemble checkpoints, plus the file SHA-256 and the source zip. **Pass:** all 19 state_dict hashes differ.
   Pre-specified remedy if the known duplicate is the only failure: drop `pre0`, record the file as epoch 105, use
   genuine random initialisation (G1, C2) as the untrained control, and re-check that the remaining 18 are unique.
2. Parameter-by-parameter comparison of `pre120` with each of the 10 IBD-adapted bodies (all `electra.*` tensors).
   Report every parameter that differs (relative RMS difference). **Pass:** every tensor of
   `encoder.layer.0`–`encoder.layer.4` is bit-identical to `pre120` in all 10 bodies.
3. Patient tables exist for all four cohorts, labels are constant within patients, and no patient is in both parts of
   any split used (AGP 80/20, the G1 probe folds). **Pass:** all true.
4. 20 random samples per cohort (rng seed 0; AGP-IBD, HMP2, Halfvarson, RISK), every cached E5 model (`ens1`..`ens10`,
   `pre120`, `pre0`): recompute all hidden states (CLS and mean, layers 0–5) in float32, eval mode, and compare with
   the cache. The E5 caches are stored in float16, whose rounding alone is up to 4.9e-4 at |x| ≈ 1, so for them the
   tolerance is 1e-4 + one float16 ulp of the cached value; the raw max |diff| is reported too. Float32 caches
   (`e4b_*_sorted`) use the plain 1e-4. **Pass:** every comparison within tolerance.
5. `evaluate()` exists and its unit tests pass. **Pass:** tests green.

G0 passes when 1–5 pass (1 after the pre-specified remedy). Only then do G1–G3 run.

## G1 — genuine random initialisation

H1: the layer-wise amplification of confounder signal comes from the architecture, not from pretraining.

Conditions (features computed fresh in float32 for every condition, stored as float16):

| | Encoder | Taxa table | Seeds |
|---|---|---|---|
| C1 Trained | `pre120` (hash-verified in G0) | GloVe (`vocab_embeddings.npy`) | 1 |
| C2 Random | `torch.manual_seed(s)`; `ElectraModel(config of pre120)` → `_init_weights` re-initialises projection, position and token-type embeddings, embedding LayerNorm and all blocks | GloVe | s = 0..4 |
| C3 Random + shuffle | the same random encoder as C2 for the same s | GloVe rows permuted among taxa (one permutation per s, rng 1000 + s, same table for every cohort and split) | 0..4 |
| C4 Random + Gaussian | the same random encoder as C2 | i.i.d. N(0, σ²), σ = std of all GloVe entries, shape 26,726 × 100 (rng 2000 + s) | 0..4 |
| C5 No encoder | none | mean of the taxa vectors (GloVe) over the sample's taxa | 1 |

Special rows (mask = column-wise min, CLS = zeros, padding = zeros) are built as in `pope_model.input_table()` from
whichever taxa table the condition uses. Using the same encoder for C2–C4 at a given seed isolates the table.

Probe rows: the rows E5 used (`e5_probe.cohort_rows`: 2,000 AGP-IBD rows, all HMP2, all Halfvarson; 2,761). AGP-only
rows (the same 2,000) are a secondary analysis.

Targets: log(n_taxa) with n_taxa = taxa kept in the 512-token input; log(read depth) with depth = total reads in the
full count matrix (`data/processed/<cohort>_X.npy`; the data are not rarefied, so this is depth before
rarefaction); depth residualised on richness = residual of log depth after OLS on log n_taxa, fitted on the outer
training rows only.

Probe: StandardScaler + Ridge. Outer GroupKFold(5) by patient (groups prefixed by cohort); α chosen from
logspace(−2, 5, 15) by an inner GroupKFold(3) on the outer training rows; R² = mean over the 5 outer folds. Every
layer 0–5, CLS and mean pooling. C5 has one feature set (reported as "layer 0, mean").

Verdict per target, on CLS, layer 5, R²(C2) = median over the 5 seeds:

| Result | Condition |
|---|---|
| A (architecture) | R²(C2) ≥ 0.8 × R²(C1) **and** R² rises from layer 0 to layer 5 in ≥ 4/5 seeds |
| B (pretraining) | R²(C2) ≤ 0.5 × R²(C1) |
| Intermediate | anything else (ratio between 0.5 and 0.8, or ratio ≥ 0.8 without the rise) |

The "rises from layer 0 to 5" test uses **mean pooling**, because the layer-0 CLS vector is the same for every sample
by construction (zero CLS input + position 0), so a CLS rise from layer 0 would be automatic. The CLS rise from layer 1
to 5 is reported alongside. A ratio with R²(C1) ≤ 0 is reported as n/a. Overall G1 verdict: the verdict of the two
primary targets (log n_taxa, log depth) when they agree, otherwise "mixed"; the residualised target is reported but
does not enter it.

Random-feature IBD baseline (kept for the paper whatever G1 shows): StandardScaler + LogisticRegression(C = 0.1,
class_weight = "balanced", max_iter = 5000) on CLS layer 5 (and mean layer 5) trained on the AGP 80% part; AUROC via
evaluate() on the AGP hold-out, HMP2, Halfvarson and RISK ileum, for C1–C5.

Secondary GloVe criterion: if |median over seeds of AGP hold-out AUROC (C3) − the same for C2| ≤ 0.02 (CLS layer 5,
sample level), GloVe semantics do not help a random model. Says nothing about trained models.

## G2 — E5b with 10 seeds at patient level

H2: training the head longer moves HMP2 AUROC in opposite directions for the two models.

Features: the cached E5 CLS of layer 5 (checked in G0 item 4). Head: E5b's `pope` config unchanged (dropout 0.2 →
Linear 200→200 → GELU → dropout → Linear 200→2, init N(0, 0.02), MSE on softmax[:,1], weighted sampler with
replacement, SGD lr 0.01 momentum 0.9, batch 32). Trained on the AGP 80% part for 20 epochs; scored after every
epoch 0..20. Seeds 0..9; the torch seed of a head is `1000 × index(model) + seed` with E5b's model order (so seed
controls init, dropout and batch order). Head weights saved after every epoch (`data/gates/g2_heads/`). The config is
written to `results/gates/g2_config.json`.

Statistic (per cohort): Δ_s = patient-level AUROC(epoch 10) − AUROC(epoch 1) for seed s;
D = mean_s Δ_s(Pretrained) − mean_s Δ_s(IBD-adapted). 95% CI of D: 2,000 cluster-bootstrap resamples of patients
(seed 0); in each resample every seed's Δ is recomputed and averaged over seeds before taking the difference.

| Result | Condition |
|---|---|
| Full pass | CI of D excludes 0, D ≥ 0.10, Δ(Pretrained) > 0 in ≥ 8/10 seeds and Δ(IBD-adapted) < 0 in ≥ 8/10 seeds |
| Partial | CI excludes 0 but the full-pass conditions do not all hold (e.g. both fall, unequally) |
| Fail | CI includes 0 and its half-width ≤ 0.15 |
| Inconclusive | CI includes 0 and its half-width > 0.15 |

Primary cohort HMP2 (inferred IDs, calibrated). Secondary: RISK ileum (real IDs, one sample per patient) and
Halfvarson (real IDs). HMP2 sensitivity: `coarse70` clusters and sample level. If only HMP2 shows it, it is reported
as cohort-specific.

## G3 — geometry and whitening

Scope rule from the plan: parts b and c run only if G2 (HMP2) is a full or partial pass; otherwise only part a.

Part a (always), per body on the AGP 80% CLS layer-5 features: mean L2 norm; covariance eigenvalues; effective rank
(participation ratio (Σλ)²/Σλ²); position of Δμ_train (IBD mean − control mean) in the spectrum, as (i) the rank of
the eigenvector with the largest |cos| to Δμ_train, (ii) the share of ‖Δμ_train‖² in the top 10 PCs, (iii) the
Rayleigh quotient Δμᵀ Σ Δμ / ‖Δμ‖² as a percentile of the eigenvalues; cosine(Δμ_train, Δμ_HMP2) with HMP2 class
means taken over patient means. IBD-adapted reported per body and as the median over bodies.

Part b (conditional): T0 raw; T1 center, then divide by one scalar so the mean norm is 1 (equalises mean norm across
models); T2 per-dimension z-score; T3 ZCA whitening with ε = 1e-3 × mean eigenvalue. Every transform is fitted on the
AGP 80% part and applied unchanged to all other sets. Heads retrained exactly as in G2 (10 seeds); D_T computed as in
G2.

| Result | Condition (against D_raw from T0) |
|---|---|
| 1 Scale | D_T1 ≤ 0.3 × D_raw and the CI of D_T1 includes 0 |
| 2 Spectral | not 1, and D_T3 ≤ 0.3 × D_raw and the CI of D_T3 includes 0 |
| 3 Still a puzzle | D_T3 > 0.5 × D_raw and the CI of D_T3 excludes 0 |
| Borderline | D_T3 between 0.3× and 0.5× D_raw (or any case not covered above) |

Validity: if the AGP hold-out AUROC at epoch 10 (seed mean, sample level) after T3 is more than 0.05 below T0 for
either model, T3 is "inconclusive"; then T3 is repeated with ε × 10 and with whitening restricted to the top-k PCs
that explain 95% of the variance, and both are reported.

Part c (conditional): L2 logistic regression (class_weight balanced) on T0 features over C = logspace(−5, 2, 29). The
head is an MLP, so its weight vector w_t is the effective linear weight: the mean over AGP 80% rows of
∂(logit₁ − logit₀)/∂x, head in eval mode. For each epoch t, the C maximising cos(w_t, w_C) and that cosine are
recorded. Criterion: max cosine ≥ 0.9 at every epoch 1–10 (median over seeds) ⇒ early stopping ≈ ridge here.

## Reporting

Every gate's outcome is reported, pass or not, with the row of the plan's decision table it lands in, in
`results/gates/summary.md`. Deviations from this file, if any become necessary, are listed there with the reason.
