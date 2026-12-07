# Confirmatory validation plan: early-stopped heads and disease-direction alignment on new IBD cohorts

*Draft, 2026-12-07. Not yet frozen: see "Decisions before freezing". The editable copy is the project's Claude Doc.*

The test asks two findings again, this time on 4 to 6 new public IBD 16S cohorts that played no part in E4–E10. Every prediction, threshold and analysis is frozen before any new cohort is scored. All earlier results rest on one training cohort (AGP-IBD) and two test cohorts (HMP2, Halfvarson), so they stay exploratory until they hold out of sample.

## Claims under test

**C1. Early-stopped heads transfer better than heads selected in-domain.**
- In E5b, Pope's head recipe on frozen features peaks on HMP2 at 1 epoch (ensemble 0.653) and falls to 0.474 at 50 epochs. Over the same epochs, AGP-IBD hold-out rises from 0.702 to 0.739 by epoch 10.
- Halfvarson falls less, from 0.807 to 0.775.
- Strong L2 (C = 1e-4) matches the 1-epoch head; weak L2 does not.
- On Micro16S (E9), Halfvarson peaks at 2–5 epochs, while HMP2 sits below chance throughout.

**C2. Transfer tracks the alignment of disease directions.**
- In E10, across 159 feature spaces, the AUROC of the class-mean-difference classifier tracks cos(Δμ_AGP, Δμ_test): Spearman ρ 0.78 on HMP2 and 0.74 on Halfvarson.
- The mean-difference classifier beats LR at C = 1.
- Known weaknesses: Δμ_test uses the same samples it is scored on, so part of the correlation is expected by construction. Most single-space cosines also sit inside the label-shuffle null.

The two claims are likely one mechanism. A linear head trained briefly from a small initialisation, or with a heavy L2 penalty, points close to Δμ_train. H3 tests that link directly.

## Cohorts

| Cohort | Population | Region, platform | IBD / control (stool) | Accession | V4 route | Tier |
| --- | --- | --- | --- | --- | --- | --- |
| [RISK, Gevers 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4059512) | US/Canada, paediatric new-onset CD, treatment-naive | V4 515F/806R, MiSeq 2×175 | 304 stool samples; MicrobiomeHD stool subset 146 CD / 16 non-IBD | PRJNA237362, Qiita 1939 | start | Primary |
| [Zhou 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5790872) | China, adults | V4 515F/806R, MiSeq 2×250 | 72 CD + 51 UC / 73 healthy | PRJEB22028 | start | Primary |
| [Jacobs 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5247316) | US, IBD families | V4 F515/R806, HiSeq 2000, 101 nt | 26 CD + 10 UC (remission) / 54 healthy relatives | PRJNA324147 | prefix | Primary |
| [Clooney 2021, Manitoba](https://pmc.ncbi.nlm.nih.gov/articles/PMC7873428) | Canada, adults, 3 visits | V3–V4 341F/805R, MiSeq 2×300 | 186 CD + 144 UC / 79 healthy (1,165 samples) | PRJNA414072 | inside | Primary |
| [Clooney 2021, Cork](https://pmc.ncbi.nlm.nih.gov/articles/PMC7873428) | Ireland, adults, 3 visits | V3–V4 341F/805R, MiSeq 2×300 | 117 CD + 84 UC / 82 healthy (625 samples) | PRJNA414072 | inside | Primary |
| [Forbes 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6292067) | Canada, adults | V4 515F/806R, MiSeq 2×300 | 20 CD + 19 UC / 23 healthy | not in paper | start | Optional |
| [Morgan 2012, Papa 2012, Willing 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC5716994) (MicrobiomeHD) | US, Sweden | 454; regions to confirm | 108/18, 66/24, 45/35 | MicrobiomeHD Zenodo | none | Secondary, Micro16S only |

HMP2 and Halfvarson stay in the folds but are reported separately: they shaped the hypotheses, so they cannot confirm them. Two other cohorts are left out unless a primary cohort fails its quality gate:
- Pascal 2017 (Spain/Belgium, V4) has no public accession.
- Hall 2017 is shotgun and would need the E8 k-mer pipeline.

## Mapping into both models

1. **Denoise.** Remove primers with cutadapt, then run DADA2 per sequencing run with the same truncation rules in every cohort. Remove chimeras per cohort.
2. **Map to Pope's vocabulary** (26,726 ASVs, the 140 nt after 515F), with `src/c1_v4_map.py`:
    - V4 cohorts (route `start`): exact match of the first 140 nt.
    - Clooney V3–V4 (route `inside`): the window is cut out after the 515F site, then matched exactly.
    - Jacobs 101-nt reads (route `prefix`): matched as prefixes, with ambiguous hits shared out by EM.
3. **Micro16S.** Each cohort's own ASVs are embedded with m16s_002, as in `src/e9_micro16s_embed.py`. As a sensitivity check, the V4 window is embedded too.
4. **Sample filters, fixed now.**
    - Keep a sample with at least 5,000 reads and at least 50% of reads mapped.
    - A cohort with a median mapped fraction below 60% leaves the primary Pope analysis.
    - Primary analysis uses one sample per subject (the first visit). The sensitivity analysis uses all visits, with a subject-clustered bootstrap.
5. **Label-blind quality pass.** Check mapping rates, depth and richness with disease labels hidden. This is the only step that may run before the plan is frozen.

## Pre-registered predictions

Primary tests are Holm-corrected at α = 0.05 and pooled over the primary cohorts. Pooling uses a DerSimonian–Laird random-effects meta-analysis, with standard errors from a subject-clustered bootstrap.

| ID | Prediction | Primary statistic | Confirmed if | Refuted if |
| --- | --- | --- | --- | --- |
| **H1** (primary) | Heads stopped after 1 epoch transfer better than heads stopped at the best in-domain epoch | Δ = AUROC(epoch 1) − AUROC(e\*), 10-head ensemble on Pope's ensemble bodies | Pooled Δ > 0 and Δ > 0 in at least 4 of 5 cohorts | 90% CI of pooled Δ below +0.02 |
| **H2** (primary) | Held-out AUROC of the mean-difference classifier rises with cos(Δμ_train, Δμ_test) across feature spaces | Spearman ρ over E10's spaces; Δμ_test from half the test subjects, AUROC from the other half (50 splits) | Pooled ρ > 0.3, lower 95% bound > 0 (bootstrap clustered by model family) | Lower bound ≤ 0 |
| H1b | Strongest L2 (C = 1e-4) beats C = 1 | Δ AUROC | Pooled Δ > 0 | Pooled Δ ≤ 0 |
| H1c | Same early-stopping gain on Micro16S (pretrained body) | Δ at epoch 2 vs e\* | Pooled Δ > 0 | Pooled Δ ≤ 0 |
| H1d | Leaving one training study out picks an early epoch | Selected epoch per fold | ≤ 3 in at least 4 of 5 folds | ≥ 10 in 3 or more folds |
| H2b | Mean-difference classifier beats LR at C = 1 | Median AUROC difference over spaces | Pooled median > 0 | Pooled median ≤ 0 |
| H2c | Label-free: spaces whose directions agree across training studies transfer better | ρ(mean pairwise cos of training-study Δμ, held-out AUROC) | ρ > 0 pooled | ρ ≤ 0 pooled |
| H3 | The 1-epoch head points along Δμ_train and turns away with training | cos(w_epoch, Δμ_train) against epoch | Falls in every fold | Does not fall in most folds |

Also reported, without a prediction:
- AUROC of richness plus depth alone (as in E5c).
- The share of cohorts where cos(Δμ_train, Δμ_test) < 0.

**Power (approximate).** With 150–400 subjects per cohort, the paired Δ has a standard error of about 0.015–0.03. Five pooled cohorts then detect Δ ≈ 0.03 at about 80% power when heterogeneity is small. A simulation from the E5b predictions should replace this estimate before freezing.

## Leave-one-study-out design

|  | Regime A: AGP only | Regime B: leave one study out |
| --- | --- | --- |
| Training | AGP-IBD | AGP-IBD, HMP2, Halfvarson and every new cohort except the held-out one |
| Held out | Each new cohort | Each new cohort; AGP once as a sensitivity |
| In-domain split for e\* | 20% of AGP subjects | 20% of subjects per training study |
| Class balance | Pope's weighted sampler | Sampler weighted by study × class |
| Hypotheses | H1, H1b, H1c, H2, H2b, H3 | H1d, H2c; H1 and H2 as secondary |

Fixed across both regimes:
- **Encoders.** Frozen: Pope's 10 ensemble bodies, pre120, pre0, and Micro16S pre, rand and bag.
- **Heads.** Pope's recipe (`config.yaml`, e5b.pope), 10 seeds, E5b epoch checkpoints, and E5b's grid of C.
- **Nested selection (regime B).** Training studies are left out one at a time inside each fold.
- **Clooney sites.** Manitoba and Cork are also held out together as a sensitivity, since they share a lab.
- **Metrics.** AUROC is primary; AUPRC and calibration slope are secondary. CIs come from 2,000 subject-level bootstrap resamples.

**Freeze procedure.**
1. Run the analysis end to end on HMP2 and Halfvarson.
2. Run the label-blind quality pass on the new cohorts.
3. Register this plan, the code commit hash and the list of feature spaces on OSF.
4. Unblind once. Log any later change as a deviation.

## Compute estimate

The whole run takes about one day of machine time on an 8-core laptop, with no GPU. Model steps are scaled from this repo's logs; download and denoising times are assumptions.

| Step | Basis | Estimate |
| --- | --- | --- |
| Download about 2,850 samples | assumed 10–20 MB per sample | 30–60 GB, a few hours |
| Cutadapt + DADA2 | assumed 1–2 CPU-min per sample | 4–8 h on 8 cores |
| Map to Pope vocabulary | exact match / EM | < 1 h |
| Pope encoders, 12 models | E5: 140 s per 8,571 samples per model | ~10 min |
| Micro16S embedding + transformer | E9: 646 s per 8,571 samples | < 1 h |
| Heads, regime A | E5b: 60 heads in 1.3 min on 4 workers | ~15 min |
| Heads, regime B nested (~7,200 runs) | ~5 s per run | 2–3 h on 4 workers |
| Alignment (H2, H2c) | E10 per-space work | 1–3 h |

People time, mostly spent on metadata curation, is likely 1–2 weeks.

## Decisions before freezing

- [ ] Primary contrast for H1: epoch 1 against the in-domain best epoch (proposed), or against a fixed epoch 10.
- [ ] Smallest effects of interest: +0.02 AUROC for H1, ρ > 0.3 for H2.
- [ ] Label-blind mapping rate for Zhou 2018 (a low rate makes it Micro16S-only).
- [ ] Forbes 2018 accession, or drop it.
- [ ] 16S regions of the MicrobiomeHD 454 cohorts.
- [ ] Registry (OSF) and timing of code release.

The Micro16S code and checkpoint ship without a licence. They are used locally, as in E9.

## Scripts (first steps)

```bash
python src/c1_cohorts.py --list                    # the registry above
python src/c1_cohorts.py --runs                    # ENA run tables -> data/raw/confirm/<cohort>/runs.tsv
python src/c1_cohorts.py --runs --download --cohorts zhou2018
# cutadapt + DADA2 per cohort -> seqtab.tsv (not yet scripted)
python src/c1_v4_map.py --cohort zhou2018 --seqtab ~/confirm_work/zhou2018/seqtab.tsv
python -m pytest src/test_c1_v4_map.py
```
