"""Shared evaluation for the gate checks (prereg/gates_v1.md, G0 item 5).

evaluate(scores, labels, patient_ids) returns, for one score vector:
  sample_auroc    AUROC over samples
  patient_auroc   AUROC over patients, each patient scored by the mean of its samples' scores
  *_ci_lo/hi      95% percentile CIs from a cluster bootstrap that resamples PATIENTS with replacement
                  (2,000 rounds by default); a drawn patient brings all of its samples
plus counts. A patient must carry one label; a mixed patient raises, because it means the grouping is wrong.

The same resampling drives every gate statistic that needs a CI (G2's D, G3's D under each transform):
`patient_resamples` draws patient indices once, and callers evaluate every score vector on the same draws, so
paired differences keep their correlation.

AUROC is computed with the Mann-Whitney U statistic on midranks (ties count one half), which is what
sklearn.metrics.roc_auc_score returns; `test_gate_eval.py` checks the two agree.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_BOOT = 2000


def auroc(y, s):
    """AUROC of scores s for binary labels y (1 = positive). NaN if only one class is present."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(np.asarray(s, dtype=float))
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auroc_rows(y, S):
    """AUROC of every row of S (k, n) against labels y (n,), vectorised; NaN rows if one class only."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    S = np.atleast_2d(np.asarray(S, dtype=float))
    if n1 == 0 or n0 == 0:
        return np.full(len(S), np.nan)
    r = rankdata(S, axis=1)
    return (r[:, y].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def patient_table(labels, patient_ids):
    """(codes, patient_labels): integer patient code per sample (0..P-1, by first appearance) and one label per patient."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(patient_ids)).astype(str))
    labels = np.asarray(labels).astype(int)
    lab = np.full(len(uniq), -1)
    for c, y in zip(codes, labels):
        if lab[c] == -1:
            lab[c] = y
        elif lab[c] != y:
            raise ValueError(f"patient {uniq[c]!r} has samples with different labels")
    return codes, lab


def patient_means(scores, codes, n_patients):
    """Mean score per patient. scores may be (n,) or (k, n); returns (P,) or (k, P)."""
    s = np.asarray(scores, dtype=float)
    counts = np.bincount(codes, minlength=n_patients)
    if s.ndim == 1:
        return np.bincount(codes, weights=s, minlength=n_patients) / counts
    return np.stack([np.bincount(codes, weights=r, minlength=n_patients) / counts for r in s])


def patient_resamples(patient_labels, n_boot=N_BOOT, seed=0):
    """(n_boot, P) patient indices drawn with replacement; draws holding a single class are redrawn."""
    rng = np.random.default_rng(seed)
    P = len(patient_labels)
    out = np.empty((n_boot, P), dtype=np.int64)
    b = 0
    while b < n_boot:
        pick = rng.integers(0, P, P)
        if patient_labels[pick].min() != patient_labels[pick].max():
            out[b] = pick
            b += 1
    return out


def members(codes, n_patients):
    """List of sample-index arrays, one per patient."""
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.cumsum(np.bincount(codes, minlength=n_patients))[:-1])


def evaluate(scores, labels, patient_ids, n_boot=N_BOOT, seed=0):
    """Sample- and patient-level AUROC with patient-cluster-bootstrap 95% CIs (see module docstring)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    if not (len(scores) == len(labels) == len(patient_ids)):
        raise ValueError("scores, labels and patient_ids must have the same length")
    codes, plab = patient_table(labels, patient_ids)
    P = len(plab)
    pmean = patient_means(scores, codes, P)
    groups = members(codes, P)
    draws = patient_resamples(plab, n_boot, seed)
    samp, pat = np.empty(n_boot), np.empty(n_boot)
    for b, pick in enumerate(draws):
        idx = np.concatenate([groups[g] for g in pick])
        samp[b] = auroc(labels[idx], scores[idx])
        pat[b] = auroc(plab[pick], pmean[pick])
    s_lo, s_hi = np.percentile(samp, [2.5, 97.5])
    p_lo, p_hi = np.percentile(pat, [2.5, 97.5])
    return {"sample_auroc": auroc(labels, scores), "sample_ci_lo": s_lo, "sample_ci_hi": s_hi,
            "patient_auroc": auroc(plab, pmean), "patient_ci_lo": p_lo, "patient_ci_hi": p_hi,
            "n_samples": len(labels), "n_patients": P, "n_pos_patients": int(plab.sum()),
            "n_neg_patients": int(P - plab.sum()), "n_boot": n_boot}


def patient_auroc_matrix(score_mat, labels, patient_ids):
    """Patient-level AUROC for every row of score_mat (k, n), plus what a bootstrap over the same patients needs.

    Returns (point (k,), pmeans (k, P), patient_labels (P,)).
    """
    codes, plab = patient_table(labels, patient_ids)
    pm_ = patient_means(np.atleast_2d(score_mat), codes, len(plab))
    return np.array([auroc(plab, r) for r in pm_]), pm_, plab


def boot_auroc_rows(pmeans, plab, draws):
    """(n_boot, k) patient-level AUROC of each row of pmeans (k, P) on each draw of patient indices."""
    pmeans = np.atleast_2d(pmeans)
    return np.stack([auroc_rows(plab[pick], pmeans[:, pick]) for pick in draws])


def boot_sample_auroc_rows(S, labels, codes, n_patients, draws):
    """(n_boot, k) SAMPLE-level AUROC of each row of S (k, n) on cluster resamples: each drawn patient brings all of
    its samples."""
    groups = members(codes, n_patients)
    S = np.atleast_2d(S)
    out = np.empty((len(draws), len(S)))
    for b, pick in enumerate(draws):
        idx = np.concatenate([groups[g] for g in pick])
        out[b] = auroc_rows(labels[idx], S[:, idx])
    return out


def permutation_check(labels, patient_ids, n_perm=200, seed=0):
    """Pre-registration rule 2: score random noise against the real labels, and real-looking scores against
    patient-permuted labels. Returns the mean and the 2.5/97.5 percentiles of patient-level AUROC over n_perm draws;
    a correct pipeline centres on 0.5."""
    rng = np.random.default_rng(seed)
    codes, plab = patient_table(labels, patient_ids)
    vals = []
    for _ in range(n_perm):
        noise = rng.normal(size=len(codes))
        vals.append(auroc(plab, patient_means(noise, codes, len(plab))))
    v = np.array(vals)
    return {"mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
            "n_perm": n_perm}
