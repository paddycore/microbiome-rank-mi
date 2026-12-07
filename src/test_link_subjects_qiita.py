import numpy as np

import link_subjects_qiita as lq


def _toy(seed=0, n_vocab=60, n_samples=30, n_subjects=10):
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    core = ["".join(rng.choice(bases, 95)) for _ in range(n_vocab // 2)]
    # pairs of vocab sequences that agree on [1:91] and differ after it: a 90-nt read cannot tell them apart
    vocab = [c + "".join(rng.choice(bases, 46)) for c in core for _ in range(2)]
    names = [f"1629.S{i:03d}" for i in range(n_samples)]
    subjects = np.repeat(np.arange(n_subjects), n_samples // n_subjects).astype(str)
    X = rng.poisson(rng.gamma(0.4, 200, size=(n_samples, n_vocab))).astype(float)
    X[:, 0] += 1                                             # no empty rows
    return vocab, names, subjects, X


def test_windows_merge_ids_that_share_the_read_window():
    vocab, *_ = _toy()
    v2w, idx = lq.windows(vocab)
    assert len(idx) == len(vocab) // 2
    assert (v2w[0::2] == v2w[1::2]).all()


def test_project_sums_columns_per_window():
    X = np.array([[1.0, 2.0, 3.0], [0.0, 5.0, 1.0]])
    assert np.allclose(lq.project(X, np.array([0, 1, 0]), 2), [[4, 2], [1, 5]])


def test_link_recovers_rows_and_order_check_catches_a_swap():
    vocab, names, subjects, X = _toy()
    v2w, idx = lq.windows(vocab)
    A = lq.project(X, v2w, len(idx))                           # Pope's rows, in sample-name order
    rng = np.random.default_rng(1)
    B = lq.project(X * rng.uniform(0.8, 1.2, X.shape), v2w, len(idx))   # the same samples, re-sequenced
    S = lq.affinity(A, B)
    t = lq.link_rows(S, names, subjects)
    assert (t.sample_id.to_numpy() == np.asarray(names)).all()
    y = np.zeros(len(names), int)
    assert lq.check(t, S, names, y, y) == []
    swapped = t.copy()
    swapped.loc[[3, 4], "sample_id"] = swapped.loc[[4, 3], "sample_id"].to_numpy()
    assert any("order" in f for f in lq.check(swapped, S, names, y, y))


def test_check_flags_label_mismatch():
    vocab, names, subjects, X = _toy()
    v2w, idx = lq.windows(vocab)
    A = lq.project(X, v2w, len(idx))
    S = lq.affinity(A, A)
    t = lq.link_rows(S, names, subjects)
    y = np.zeros(len(names), int)
    dx = y.copy()
    dx[5] = 1
    assert any("diagnosis" in f for f in lq.check(t, S, names, y, dx))
