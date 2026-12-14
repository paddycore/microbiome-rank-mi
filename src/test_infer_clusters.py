import numpy as np

import infer_clusters as ic


def test_recovers_planted_subjects_within_labels():
    rng = np.random.default_rng(0)
    sets, y = [], []
    for s in range(12):
        core = set(rng.choice(5000, 200, replace=False).tolist())
        for _ in range(4):
            keep = set(rng.choice(sorted(core), 160, replace=False).tolist())
            sets.append(keep | set(rng.choice(5000, 40).tolist()))
            y.append(s % 2)
    y = np.array(y)
    D = ic.jaccard_distance(sets)
    t = ic.calibrate(D, y, 12)
    g = ic.cluster(D, y, t)
    assert len(set(g)) == 12
    truth = np.repeat(np.arange(12), 4)
    assert all(len(set(g[truth == s])) == 1 for s in range(12))
    assert all(len({lab.split(":")[0] for lab in g[y == c]}) == 1 for c in (0, 1))
