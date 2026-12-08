"""One table across inferred-cluster levels: results/cluster_ci_inferred_summary.md.

Reads results/cluster_ci_inferred_<level>.csv (src/cluster_recheck.py --inferred <level>) and
data/subjects/inferred/levels.csv (src/infer_clusters.py). Lists every comparison whose published sample-level CI
excluded the null (E4b per-seed heads summarised by count), with the subject-clustered CI at the `matched` level and
the verdict at each level.
"""
from datetime import datetime

import pandas as pd

from _paths import RESULTS
from cluster_boot import SUBJECTS

LEVELS = ["matched", "calibrated", "coarse70"]
SYM = {"above": "excl. ↑", "below": "excl. ↓", "includes": "incl."}


def main():
    L = {l: pd.read_csv(RESULTS / f"cluster_ci_inferred_{l}.csv") for l in LEVELS}
    lv = pd.read_csv(SUBJECTS / "inferred" / "levels.csv")
    m = L["matched"].copy()
    for l in LEVELS:
        m[l] = L[l].cluster_verdict
    out = ["# Inferred-patient sensitivity analysis of cross-study CIs\n",
           f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/cluster_report.py`._\n",
           "Patient IDs are not available (Tataru & David's per-sample files are offline), so samples were grouped "
           "into patient-like clusters by taxa similarity (`src/infer_clusters.py`) and the bootstrap resampled "
           "clusters (`src/cluster_recheck.py`). These are inferred clusters, not patient IDs. Levels:\n",
           "| Cohort | Level | Clusters | Control clusters | Largest |", "|---|---|---|---|---|"]
    for r in lv.itertuples():
        out.append(f"| {r.cohort} | {r.level} | {r.clusters} | {r.control_clusters} | {r.max_size} |")
    out += ["\n`matched`: Halfvarson cut to its published 9 controls and 109 IBD patients (Halfvarson et al. 2017); "
            "HMP2 at the similarity threshold that gives Halfvarson 118. `calibrated`: one threshold giving Halfvarson "
            "118 in total (only 6 control clusters, so wider). `coarse70`: a looser threshold, fewer clusters.\n"]
    for l in LEVELS:
        d = L[l]
        out.append(f"- `{l}`: {int((d.sample_verdict != 'includes').sum())} of {len(d)} sample-level CIs excluded the "
                   f"null; {int((d.cluster_verdict != 'includes').sum())} still do. Median CI width ×"
                   f"{d.width_ratio.median():.2f} (HMP2 ×{d[d.cohort == 'HMP2'].width_ratio.median():.2f}, Halfvarson "
                   f"×{d[d.cohort == 'Halfvarson'].width_ratio.median():.2f}).")
    keep = m[(m.section != "e4b") & ((m.sample_verdict != "includes") | (m.section == "repro"))]
    out += ["\n## Comparisons whose published CI excluded the null (and the reproduction)\n",
            "Null = 0 for Δ, 0.5 for AUROC.\n",
            "| Section | Comparison | Cohort | Estimate [sample CI] | Clustered CI (matched) | matched | calibrated | coarse70 |",
            "|---|---|---|---|---|---|---|---|"]
    for r in keep.itertuples():
        out.append(f"| {r.section} | {r.comparison} | {r.cohort} | {r.estimate:+.3f} [{r.sample_lo:+.3f}, "
                   f"{r.sample_hi:+.3f}] | [{r.cluster_lo:+.3f}, {r.cluster_hi:+.3f}] | "
                   + " | ".join(SYM[getattr(r, l)] for l in LEVELS) + " |")
    e = m[(m.section == "e4b") & (m.sample_verdict != "includes")]
    out += [f"\nE4b (fresh linear heads, per seed): {len(e)} CIs excluded 0.5 at sample level, "
            f"{int((e.matched != 'includes').sum())} still do at `matched`.\n",
            "Not re-checked (need raw arrays or cached features): E5c, the E10 label-shuffle null, the E5b "
            "logistic-regression sweep. AGP-IBD in-domain numbers also ignore repeated samples per participant."]
    (RESULTS / "cluster_ci_inferred_summary.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
