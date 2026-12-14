"""Unit tests for gate_common.evaluate() (prereg/gates_v1.md, G0 item 5). Run before any gate: pytest src/test_gate_common.py"""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from gate_common import auroc, evaluate, patient_table


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = rng.integers(0, 10, 300).astype(float)          # many ties
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_random_labels_give_chance():
    rng = np.random.default_rng(0)
    n = 4000
    s = rng.normal(size=n)
    y = rng.integers(0, 2, n)
    pid = np.repeat(np.arange(n // 4), 4)
    y = y.reshape(-1, 4)[:, :1].repeat(4, 1).ravel()     # one label per patient
    r = evaluate(s, y, pid, n_boot=500)
    assert abs(r["auroc_sample"] - 0.5) < 0.03
    assert abs(r["auroc_patient"] - 0.5) < 0.05
    assert r["sample_lo"] < 0.5 < r["sample_hi"]
    assert r["patient_lo"] < 0.5 < r["patient_hi"]


def test_perfect_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    r = evaluate(y.astype(float), y, ["a", "a", "b", "c", "c", "d"], n_boot=200)
    assert r["auroc_sample"] == 1 and r["auroc_patient"] == 1 and r["sample_lo"] == 1 and r["patient_lo"] == 1


def test_patient_aggregation_by_mean():
    s = np.array([0.1, 0.9, 0.4, 0.6])
    y = np.array([0, 0, 1, 1])
    ps, py, codes = patient_table(s, y, ["p", "p", "q", "q"])
    assert ps.tolist() == pytest.approx([0.5, 0.5])
    assert py.tolist() == [0, 1]
    assert codes.tolist() == [0, 0, 1, 1]
    assert evaluate(s, y, ["p", "p", "q", "q"], n_boot=50)["auroc_patient"] == 0.5


def test_mixed_labels_in_a_patient_raise():
    with pytest.raises(ValueError):
        patient_table([0.1, 0.2], [0, 1], ["p", "p"])


def test_cluster_bootstrap_is_wider_when_samples_repeat():
    """Duplicating every patient's sample 10 times must not narrow the patient-cluster CI (it would for a naive
    sample bootstrap)."""
    rng = np.random.default_rng(3)
    G = 60
    y = rng.integers(0, 2, G)
    s = y * 0.5 + rng.normal(size=G)
    one = evaluate(s, y, np.arange(G), n_boot=1000)
    rep = evaluate(np.repeat(s, 10), np.repeat(y, 10), np.repeat(np.arange(G), 10), n_boot=1000)
    assert rep["auroc_sample"] == pytest.approx(one["auroc_sample"])
    assert rep["sample_hi"] - rep["sample_lo"] == pytest.approx(one["sample_hi"] - one["sample_lo"], abs=1e-9)
