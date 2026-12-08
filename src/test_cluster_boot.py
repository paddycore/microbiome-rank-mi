import numpy as np
from sklearn.metrics import roc_auc_score

import cluster_boot as cb


def _data(n=120, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, y * 0.5 + rng.normal(size=n), y * 0.3 + rng.normal(size=n)


def test_singleton_groups_equal_sample_bootstrap():
    y, a, b = _data()
    assert np.allclose(cb.auroc_ci(y, a), cb.auroc_ci(y, a, groups=np.arange(len(y))))
    assert np.allclose(cb.delta_auroc_ci(y, a, b), cb.delta_auroc_ci(y, a, b, groups=np.arange(len(y))))


def test_matches_legacy_sample_bootstrap():
    """groups=None must reproduce the loop the reports used (e4_report.paired_delta, evaluate.bootstrap_ci)."""
    y, a, b = _data()
    rng = np.random.default_rng(0)
    boot = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(1000)) if y[i].min() != y[i].max()]
    lo, hi = np.percentile([roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in boot], [2.5, 97.5])
    _, lo2, hi2 = cb.delta_auroc_ci(y, a, b)
    assert np.isclose(lo, lo2) and np.isclose(hi, hi2)


def test_cluster_draw_keeps_whole_subjects():
    groups = np.repeat(np.arange(10), 5)
    for idx in cb.resamples(50, groups, n_boot=20, seed=3):
        assert len(idx) == 50
        drawn = groups[idx]
        for g in np.unique(drawn):
            assert (drawn == g).sum() % 5 == 0


def test_cluster_ci_wider_when_subjects_replicate():
    """Duplicating each subject's rows 5x leaves the AUROC unchanged; the sample bootstrap then becomes much too
    narrow, while the cluster bootstrap stays close to the CI on one row per subject."""
    y, a, _ = _data(n=60, seed=7)
    Y, A, g = np.repeat(y, 5), np.repeat(a, 5), np.repeat(np.arange(60), 5)
    _, lo1, hi1 = cb.auroc_ci(y, a)
    _, lo_s, hi_s = cb.auroc_ci(Y, A)
    _, lo_c, hi_c = cb.auroc_ci(Y, A, groups=g)
    assert hi_s - lo_s < 0.6 * (hi1 - lo1)
    assert abs((hi_c - lo_c) - (hi1 - lo1)) < 0.25 * (hi1 - lo1)


def test_repeat_list_delta():
    y, a, b = _data()
    d, _, _ = cb.delta_auroc_ci(y, [a, a], b)
    assert np.isclose(d, roc_auc_score(y, a) - roc_auc_score(y, b))
