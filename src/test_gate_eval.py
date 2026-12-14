"""Unit tests for gate_eval.evaluate (G0 item 5): agreement with sklearn, random labels give 0.5, CI behaviour."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from gate_eval import auroc, evaluate, patient_auroc_matrix, patient_resamples, boot_auroc_rows, permutation_check


def _cohort(n_patients=80, per=(1, 6), pos_frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(per[0], per[1] + 1, n_patients)
    plab = (rng.random(n_patients) < pos_frac).astype(int)
    plab[:2] = [0, 1]
    pid = np.repeat(np.arange(n_patients), sizes)
    y = plab[pid]
    return y, pid, rng


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = rng.integers(0, 5, 300).astype(float)   # many ties
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_random_labels_give_half():
    """Rule 2 of the pre-registration: scores unrelated to the labels must give AUROC near 0.5."""
    vals = []
    for seed in range(40):
        y, pid, rng = _cohort(seed=seed)
        r = evaluate(rng.normal(size=len(y)), y, pid, n_boot=200, seed=seed)
        vals.append(r["patient_auroc"])
        assert r["patient_ci_lo"] < r["patient_auroc"] < r["patient_ci_hi"]
    assert abs(np.mean(vals) - 0.5) < 0.03


def test_ci_covers_half_for_random_scores():
    covered = 0
    for seed in range(60):
        y, pid, rng = _cohort(seed=100 + seed)
        r = evaluate(rng.normal(size=len(y)), y, pid, n_boot=300, seed=seed)
        covered += r["patient_ci_lo"] <= 0.5 <= r["patient_ci_hi"]
    assert covered / 60 >= 0.85


def test_perfect_scores():
    y, pid, _ = _cohort(seed=3)
    r = evaluate(y.astype(float), y, pid, n_boot=100)
    assert r["sample_auroc"] == 1.0 and r["patient_auroc"] == 1.0 and r["patient_ci_lo"] == 1.0


def test_patient_level_uses_mean_score():
    y = np.array([0, 0, 1, 1, 1])
    pid = np.array(["a", "a", "b", "c", "c"])
    s = np.array([0.9, 0.1, 0.4, 0.6, 0.6])     # patient a mean 0.5, b 0.4, c 0.6
    r = evaluate(s, y, pid, n_boot=50)
    assert r["n_patients"] == 3
    assert r["patient_auroc"] == pytest.approx(0.5)   # a(0.5) vs b(0.4), c(0.6): one win, one loss


def test_mixed_label_patient_raises():
    with pytest.raises(ValueError):
        evaluate([0.1, 0.2], [0, 1], ["p", "p"])


def test_cluster_ci_wider_than_sample_ci_when_patients_repeat():
    """With strongly clustered scores, the patient bootstrap must give a wider sample-level CI than pretending
    every sample is its own patient."""
    y, pid, rng = _cohort(n_patients=60, per=(6, 6), seed=7)
    s = rng.normal(size=60)[pid] + 0.6 * y + 0.05 * rng.normal(size=len(y))
    clustered = evaluate(s, y, pid, n_boot=500)
    naive = evaluate(s, y, np.arange(len(y)), n_boot=500)
    assert (clustered["sample_ci_hi"] - clustered["sample_ci_lo"]) > 1.5 * (naive["sample_ci_hi"] - naive["sample_ci_lo"])


def test_boot_rows_match_point_on_identity_draw():
    y, pid, rng = _cohort(seed=11)
    S = rng.normal(size=(3, len(y)))
    point, pm_, plab = patient_auroc_matrix(S, y, pid)
    ident = np.arange(len(plab))[None]
    assert np.allclose(boot_auroc_rows(pm_, plab, ident)[0], point)
    draws = patient_resamples(plab, 50, 0)
    assert draws.shape == (50, len(plab))


def test_permutation_check_centres_on_half():
    y, pid, _ = _cohort(seed=5)
    r = permutation_check(y, pid, n_perm=300)
    assert abs(r["mean"] - 0.5) < 0.02 and r["lo"] < 0.5 < r["hi"]
