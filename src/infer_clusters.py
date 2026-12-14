"""Sensitivity analysis when patient IDs are unavailable: infer patient-like clusters from taxa similarity.

Samples from one person share far more taxa than samples from different people (nearest-neighbour Jaccard on the
taxa sets: median 0.60 Halfvarson, 0.54 HMP2; all pairs: 0.20, 0.19). Each cohort is clustered separately within
each label (a patient has one diagnosis) by average-linkage hierarchical clustering on 1 − Jaccard, using the taxa
saved with E4's predictions (results/preds/e4_sorted_r0_<cohort>.npz, top 512 per sample).

Cut levels (distance threshold t, the same for both cohorts):
  calibrated  t at which Halfvarson gives 118 clusters, its true patient count (Tataru & David 2020)
  matched     Halfvarson only: controls and IBD cut separately to 9 and 109 clusters, the published counts
              (Halfvarson et al. 2017, Nat Microbiol 2:17004). HMP2 uses `calibrated` (its counts are not known here).
  coarse70    t = 0.70: fewer, larger clusters. Merging patients only widens a cluster-bootstrap CI, so a
              claim that survives these levels does not hinge on under-counting repeated samples.
These are NOT patient IDs: report them as inferred clusters. Real IDs (src/link_subjects.py) supersede this.

    python src/infer_clusters.py    # writes data/subjects/inferred/<cohort>_subjects_<level>.csv
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from _paths import RESULTS
from cluster_boot import SUBJECTS

VOCAB_SIZE = 26726
HV_PATIENTS = 118
HV_BY_LABEL = {0: 9, 1: 109}   # Halfvarson et al. 2017: 9 healthy controls, 49 CD + 60 UC (49+60+9 = 118)
OUT = SUBJECTS / "inferred"


def taxa_sets(cohort):
    z = np.load(RESULTS / "preds" / f"e4_sorted_r0_{cohort}.npz")
    return [set(r[r < VOCAB_SIZE].tolist()) for r in z["ids"][:, 1:]], z["y"].astype(int)


def jaccard_distance(sets):
    n = len(sets)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = 1 - len(sets[i] & sets[j]) / len(sets[i] | sets[j])
    return D


def cluster(D, y, t):
    """Cluster labels (strings 'label:k') per row, cut at distance t within each label."""
    lab = np.empty(len(y), dtype=object)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) == 1:
            lab[idx] = f"{c}:1"
            continue
        f = fcluster(linkage(squareform(D[np.ix_(idx, idx)], checks=False), "average"), t, "distance")
        lab[idx] = [f"{c}:{k}" for k in f]
    return lab


def calibrate(D, y, target, lo=0.0, hi=1.0):
    """Smallest t whose cut gives at most `target` clusters (bisection; cluster count falls as t rises)."""
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if len(set(cluster(D, y, mid))) > target else (lo, mid)
    return hi


def main():
    data = {c: (lambda s, y: (jaccard_distance(s), y))(*taxa_sets(c)) for c in ("hv", "hmp2")}
    t_cal = calibrate(*data["hv"], HV_PATIENTS)
    levels = {"calibrated": t_cal, "coarse70": 0.70, "matched": None}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c, (D, y) in data.items():
        for name, t in levels.items():
            if name == "matched" and c == "hv":
                g = np.empty(len(y), dtype=object)
                for lab, k in HV_BY_LABEL.items():
                    m = y == lab
                    g[m] = cluster(D[np.ix_(m, m)], y[m], calibrate(D[np.ix_(m, m)], y[m], k))
                t = np.nan
            else:
                g = cluster(D, y, t if t is not None else t_cal)
                t = t if t is not None else t_cal
            pd.DataFrame(dict(row=np.arange(len(y)), sample_id=np.arange(len(y)), subject_id=g, label=y)) \
                .to_csv(OUT / f"{c}_subjects_{name}.csv", index=False)
            s = pd.Series(g).value_counts()
            rows.append(dict(cohort=c, level=name, t=round(t, 4), clusters=len(s),
                             control_clusters=sum(k.startswith("0:") for k in s.index), max_size=int(s.max())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "levels.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
