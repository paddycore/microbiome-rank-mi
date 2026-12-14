"""Null and planted-effect checks of G2's D statistic (prereg rule 2: evaluation code is tested before real runs)."""
import numpy as np

import g2_heads as g


def fake(monkeypatch, G=80, per=2, seed=0):
    rng = np.random.default_rng(seed)
    py = rng.integers(0, 2, G)
    y, pid = np.repeat(py, per), np.repeat(np.arange(G), per).astype(str)
    monkeypatch.setattr(g, "set_labels_and_patients", lambda key, level=None: (y, pid))
    monkeypatch.setattr(g, "NAMES", {"hmp2": "HMP2"})
    return rng, y


def test_random_scores_give_D_near_zero(monkeypatch):
    rng, y = fake(monkeypatch)
    P = rng.random((11, 10, 21, len(y)))
    r, _, _ = g.analyze_set(P, "hmp2", n_boot=300)
    assert r["ci_lo"] < 0 < r["ci_hi"]
    assert r["verdict"] in ("fail", "inconclusive (CI half-width > 0.15)")


def test_planted_flip_is_detected(monkeypatch):
    rng, y = fake(monkeypatch, G=120)
    P = rng.random((11, 10, 21, len(y)))
    P[0, :, 10] += 0.8 * y          # Pretrained: informative at epoch 10 only
    P[1:, :, 1] += 0.8 * y          # IBD-adapted: informative at epoch 1 only
    r, dp, di = g.analyze_set(P, "hmp2", n_boot=300)
    assert r["verdict"] == "full pass" and (dp > 0).all() and (di < 0).all()
