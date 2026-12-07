# Does the effect of longer head training transfer to the Zhou cohort?

**Draft for review, 8 December 2026.** This is a prospective analysis plan for one external test of Crohn's disease (CD) versus healthy controls (HC) in stool. A frozen version requires a dated commit recording the analysis code, cohort and preprocessing choices. Curators have already examined diagnoses, raw depth and the published sample lists. Local work also includes exploratory, diagnosis-blind vocabulary mapping. Before freezing, record any other exposure to Zhou results. If diagnosis-linked model performance has already been inspected, report this analysis as exploratory.

## Question and prior evidence

Pope's released encoders were fine-tuned on American Gut Project (AGP) IBD labels. On RISK ileal biopsies, extending training of a fresh classifier head from one to ten epochs reduced AUROC for those encoders. An exploratory comparison showed the opposite direction for the released epoch-zero encoder. Does this difference persist on independently collected adult stool? The contrast is between these particular checkpoints. A secondary question is how the fine-tuned model compares with a random forest on exactly the same patients.

Zhou is the sole external cohort for this test. RISK motivated the hypothesis, and HMP2 and Halfvarson informed earlier experiments. The broader C1 proposal examines different questions, including source-selected epochs and pooled analyses. Use a separate timestamp and disclose the shared Zhou endpoint in any later C1 analysis. [C1 proposal, PR #1](https://github.com/paddycore/microbiome-rank-mi/pull/1)

## Define the cohort before computing predictions

Use run accessions for all joins. The original study reports 72 CD cases, 51 ulcerative colitis cases and 73 healthy participants in its cross-sectional analysis, plus longitudinal sampling. ENA contains 409 paired runs. Establish the eligible subset using two published tables:

1. Take the run IDs in the `CHN-genera` worksheet of Table S3. The reanalysis describes stool, one sample per individual and exclusion of the infliximab follow-up group. [Study methods](https://doi.org/10.3389/fmolb.2020.603740) · [Table S3](https://pmc-oa-opendata.s3.amazonaws.com/PMC7848230.1/Table_3.XLSX)
2. Intersect these IDs separately with the `CHN CPI CD` and `CHN CPI HC` worksheets of Table S7. Assign the disease group from the worksheet name. Require unique run IDs, disjoint groups and an ENA match for every retained ID. This yields **50 CD and 45 HC**. The 37 possible UC runs have weaker label evidence and are outside this endpoint. [Table S7](https://pmc-oa-opendata.s3.amazonaws.com/PMC8185038.1/Table_8.XLSX) · [Original Zhou study](https://doi.org/10.1128/mSystems.00188-17) · [ENA](https://www.ebi.ac.uk/ena/browser/view/PRJEB22028)
3. Use the accompanying [95 accession-only records](zhou_run_ids.txt) for preprocessing. Their SHA-256 is `5800dbd2bde63afe0829a61b5d1bf28a4883ee9e68766bbdeac23c63ced61b61`. To verify the scoring key independently, serialize the same accessions in ascending lexical order as UTF-8 lines of `run_accession<TAB>CD_or_HC<LF>`, without a header. The expected SHA-256 is `1223eaf593209baa5f30089a53b9c26012e0758bb2b6b07d6a1268481a383f36`.

The one-per-person and treatment exclusions currently rely on the reanalysis authors' curation. If a participant/visit crosswalk becomes available before freezing, reconcile it, keep one documented pretreatment stool sample per person (earliest eligible visit, then lowest accession within a visit), and log conflicts and exclusions. If independence cannot be audited, explicitly label the uncertainty intervals as conditional on published deduplication. Confirmed repeat or ambiguous visit records must be resolved or excluded before scoring. An ENA run or BioSample alone cannot verify a distinct person.

## Preprocess once and apply the same sample mask to all methods

Use the paired FASTQs with ENA MD5 verification. Remove V4 primers, denoise and merge read pairs with DADA2, remove chimeras, and map the first 140 post-primer bases exactly to Pope's vocabulary. Sum counts of ASVs mapping to the same token. For model input, keep the top 512 tokens by descending count, breaking ties by ascending vocabulary ID, then use the repository's Pope tokenization. Keep full counts for the mapping statistics. Archive software versions, trimming parameters and run-to-batch assignments after a label-blind QC pass and before scoring. Existing exploratory UNOISE-style outputs may inform technical checks only. Use the frozen pipeline for all primary predictions.

**Proposed QC rules.** Calculate depths before the 512-token cap. Keep a sample with at least **5,000 mapped read pairs** and a mapped fraction of at least 0.50 among denoised, merged, nonchimeric reads. Treat failed or empty runs as zero for the cohort-level check. If the median mapped fraction across the 95 candidates is below 0.60 or either group has fewer than two retained participants, report feasibility and end the primary analysis. The class-count rule protects computability and gives no guarantee of precision. Of the 95 candidates, 94 reach 5,000 **raw** pairs (49 CD and 45 HC). The final analyzed population depends on processing. Record both numerators and denominators, exclusions by stage and, after the join, retention by diagnosis.

## Fit in AGP and score Zhou once

All fitted methods use the same AGP training rows from the existing stratified E5b 80/20 split (seed 0). Fit transformations, heads and forest on training rows only. The published fine-tuned encoders have prior exposure to AGP, and AGP participant-level separation remains unverified. This limits interpretation of the source holdout. Fixed epochs make the primary comparison independent of selecting a winner on that holdout. [Head recipe](../src/e5b_head.py) · [Configuration](../config.yaml)

| Method | Prespecified implementation |
| --- | --- |
| Pope fine-tuned encoders | Freeze each of the ten released IBD encoders. Use final-layer CLS features, train a fresh E5b Pope head with seeds 0–4 and save the same training trajectory at epochs 1 and 10. Average the five CD/IBD-positive probabilities per person within each encoder and epoch. |
| Training-history controls | Apply the identical head, training rows, seeds and checkpoints to `pre0` and `pre120`. The epoch-zero checkpoint retains the repository's token embeddings. Use `pre0` in the primary contrast and show `pre120` as a secondary control. [Encoder definitions](../src/e5_states.py) |
| Practical baselines | Train a presence/absence random forest on the same top-512 vocabulary features, using the repository's balanced 500-tree RF, seeds 0–4 and mean predicted probability. Also score negative observed token richness (number of distinct nonpadding IDs in the same capped input). Fix the sign before scoring. [RF settings](../src/evaluate.py) |

## Estimand and decision

For each encoder, calculate **D = AUROC(epoch 10) − AUROC(epoch 1)** on the same retained patients, with CD positive. The one primary contrast is **I = D(pre0) − mean of the ten D(fine-tuned encoder)**. Calculate AUROC for each fine-tuned encoder first, then average the ten changes. This compares single encoders on each side. The deployment comparison separately averages predictions across the ten encoders at epoch 1 and compares that ensemble with RF.

Use 5,000 paired, class-stratified bootstrap draws with NumPy `default_rng(2026)`. Within each diagnosis draw the original number of participants with replacement and reuse the identical indices for every model, epoch and contrast. Under published deduplication, one eligible run represents one participant. Recompute the entire contrast in each draw and report the 2.5th and 97.5th percentiles. The interval describes external-cohort sampling with the trained models fixed. Seeds, epochs and encoders are not independent patients.

- A 95% interval for I wholly above zero supports the predicted difference. Claim the **direction reversal** seen on RISK only if the fine-tuned mean D is also negative and D(pre0) positive. An interval wholly below zero supports the opposite ordering. An interval spanning zero leaves the interaction unresolved.
- Report all absolute AUROCs and component changes with intervals, including unfavorable results. Report paired differences for the epoch-1 ensemble versus RF and versus richness, and D(pre120), as secondary estimates. Keep one common analysis population and preserve the sign of every score.
- Interpret the external result as CD versus the sampled healthy controls in this study. A contrast with the RISK biopsy result cannot distinguish geography from specimen type. A small retained cohort can leave meaningful differences unresolved. The university diabetes cohort addresses a separate false-positive question and is outside this test.

**Before unblinding**, version the run list, exclusion rules, pipeline and model configuration, source training indices and prediction/scoring code. Dry-run the joins, metric sign and paired inference on prior or synthetic data. Record the exact commit and file digests. Generate and hash the run-keyed Zhou predictions while the scoring key is detached, then join diagnoses once. Release the analysis flow, group counts, exclusions, scores, intervals and deviations alongside the frozen protocol.
