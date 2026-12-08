"""Subject-clustered (patient-level) bootstrap for AUROC, paired ΔAUROC and Spearman ρ.

HMP2 and Halfvarson hold several samples per patient (Halfvarson: 564 samples from 118 patients), so resampling
samples treats correlated rows as independent and gives CIs that are too narrow. Here each bootstrap draw resamples
SUBJECTS with replacement and keeps all of a drawn subject's samples (Field & Welsh 2007; "cluster bootstrap").

Groups come from data/subjects/<cohort>_subjects.csv (see src/link_subjects.py): one row per sample, in the row
order of Pope's cohort arrays, with columns row, sample_id, subject_id.

RNG contract: draw b is rng.integers(0, G, G) over the G subjects (in order of first appearance). When every subject
has one sample this is exactly the per-sample bootstrap the rest of the code uses (rng.integers(0, n, n)), so
`groups=None` reproduces the published sample-level CIs bit for bit; tests check this.
Draws whose resample holds one class only are skipped, as before.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = ROOT / "data" / "subjects"


def load_groups(cohort, n=None, path=None):
    """Integer subject codes (0..G-1, by first appearance) for each row of `cohort` ('hmp2' or 'hv').

    Raises FileNotFoundError when the linking table is missing, so a caller never silently falls back to samples.
    """
    t = pd.read_csv(path or SUBJECTS / f"{cohort}_subjects.csv")
    assert (t["row"].to_numpy() == np.arange(len(t))).all(), "subject table must list every row in order"
    assert t["subject_id"].notna().all(), f"{cohort}: unlinked rows"
    if n is not None:
        assert len(t) == n, f"{cohort}: subject table has {len(t)} rows, predictions have {n}"
    return pd.factorize(t["subject_id"].astype(str))[0]


def _members(groups, n):
    """List of row-index arrays, one per subject in order of first appearance."""
    if groups is None:
        return [np.array([i]) for i in range(n)]
    codes = pd.factorize(np.asarray(groups))[0]
    order = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes))[:-1]
    return np.split(order, bounds)


def resamples(n, groups=None, n_boot=1000, seed=0, y=None):
    """Yield n_boot row-index arrays (fewer if y is given and a draw holds one class)."""
    members = _members(groups, n)
    G = len(members)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        idx = np.concatenate([members[g] for g in pick]) if groups is not None else pick
        if y is not None and y[idx].min() == y[idx].max():
            continue
        yield idx


def auroc_ci(y, p, groups=None, n_boot=1000, seed=0):
    """(AUROC, lo, hi): point estimate on all rows, 2.5/97.5 percentiles over (cluster) resamples."""
    y, p = np.asarray(y), np.asarray(p)
    bs = [roc_auc_score(y[i], p[i]) for i in resamples(len(y), groups, n_boot, seed, y)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return roc_auc_score(y, p), lo, hi


def delta_auroc_ci(y, a, b, groups=None, n_boot=1000, seed=0):
    """(AUROC(a) − AUROC(b), lo, hi) on shared resamples. `a` may be a list of score vectors (repeats): their
    AUROCs are averaged within each resample, as in e4_report.paired_delta."""
    y, b = np.asarray(y), np.asarray(b)
    A = [np.asarray(v) for v in (a if isinstance(a, (list, tuple)) else [a])]
    f = lambda i: np.mean([roc_auc_score(y[i], v[i]) for v in A]) - roc_auc_score(y[i], b[i])
    ds = [f(i) for i in resamples(len(y), groups, n_boot, seed, y)]
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return f(np.arange(len(y))), lo, hi


def spearman_ci(a, b, groups=None, n_boot=1000, seed=0):
    """(ρ, lo, hi): Spearman ρ with a (cluster) bootstrap percentile CI."""
    a, b = np.asarray(a), np.asarray(b)
    bs = [spearmanr(a[i], b[i]).statistic for i in resamples(len(a), groups, n_boot, seed)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return spearmanr(a, b).statistic, lo, hi


def design_effect(groups):
    """n samples, G subjects, mean and max samples per subject: a quick read on how much clustering there is."""
    s = pd.Series(np.asarray(groups)).value_counts()
    return dict(n=int(s.sum()), subjects=len(s), mean_per_subject=float(s.mean()), max_per_subject=int(s.max()))
