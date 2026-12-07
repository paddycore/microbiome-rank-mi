import numpy as np
import pandas as pd

import link_subjects as ls


def test_profiles_and_match_recover_shuffled_rows():
    rng = np.random.default_rng(0)
    seqs = [f"ACGT{i}" for i in range(300)]
    hits = {s: i % 250 for i, s in enumerate(seqs)}          # some ASVs share a vocab ID (summed)
    counts = rng.poisson(rng.gamma(0.3, 50, size=(40, 300)))
    st = pd.DataFrame(counts, index=[f"S{i}" for i in range(40)], columns=seqs)
    prof = ls.tataru_profiles(st, hits)
    order = rng.permutation(40)
    pope = [prof[f"S{i}"][:512] for i in order]              # Pope's rows: same profiles, different order
    res = ls.match(pope, prof)
    assert [r[0] for r in res] == [f"S{i}" for i in order]
    assert min(r[1] for r in res) == 1.0
    assert max(r[2] for r in res) < 1.0


def test_read_hits_filters_and_maps_embed_ids(tmp_path):
    f = tmp_path / "best_hits.tsv"
    f.write_text("q1\tembed1\tAAA\tAAA\t1e-50\t200\t250\t100\n"
                 "q2\tembed10\tCCC\tCCC\t1e-10\t50\t250\t100\n"
                 "q3\tembed7\tGGG\tGGG\t1e-50\t200\t250\t98.5\n")
    assert ls.read_hits(f) == {"AAA": 0}
