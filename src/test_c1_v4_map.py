"""Tests for the ASV-to-vocabulary mapping in src/c1_v4_map.py (run: pytest src/test_c1_v4_map.py)."""
import numpy as np
import pytest

from c1_v4_map import Vocab, find_primer, map_cohort, pope_input, qc_rows, read_seqtab, v4_window
from e8_metagenome_v4 import revcomp

RNG = np.random.default_rng(0)
PRIMER = "GTGCCAGCAGCCGCGGTAA"                     # one concrete reading of the degenerate 515F


def random_seq(n):
    return "".join(RNG.choice(list("ACGT"), n))


@pytest.fixture(scope="module")
def seqs():
    a = random_seq(140)
    b = a[:90] + random_seq(50)                    # shares its first 90 nt with a
    c = random_seq(140)
    return [a, b, c]


@pytest.fixture(scope="module")
def vocab(seqs):
    return Vocab(seqs)


def test_primer_is_degenerate():
    assert find_primer("AAA" + PRIMER + "CCC") == 3 + len(PRIMER)
    assert find_primer("AAA" + "GTGTCAGCCGCCGCGGTAA" + "CCC") == 3 + len(PRIMER)   # Y = T, M = C
    assert find_primer(random_seq(200), max_mismatch=0) is None


def test_start_route_takes_the_first_140_nt(seqs, vocab):
    asv = seqs[2] + random_seq(113)                # a full 253-nt V4 ASV
    assert vocab.lookup(v4_window(asv, "start")) == {2}
    assert vocab.lookup(v4_window(PRIMER + asv, "start")) == {2}     # primer left on
    assert v4_window(seqs[2][:120], "start") is None                 # too short


def test_inside_route_finds_515f_in_a_v3v4_amplicon(seqs, vocab):
    amplicon = random_seq(170) + PRIMER + seqs[0] + random_seq(130)
    assert vocab.lookup(v4_window(amplicon, "inside")) == {0}
    assert vocab.lookup(v4_window(revcomp(amplicon), "inside")) == {0}
    mutated = amplicon[:172] + ("A" if amplicon[172] != "A" else "C") + amplicon[173:]   # one primer mismatch
    assert vocab.lookup(v4_window(mutated, "inside")) == {0}


def test_prefix_route_is_ambiguous_where_entries_share_a_start(seqs, vocab):
    assert vocab.lookup(v4_window(seqs[0][:80], "prefix")) == {0, 1}
    assert vocab.lookup(v4_window(seqs[0][:101], "prefix")) == {0}
    assert vocab.lookup(v4_window(random_seq(101), "prefix")) == frozenset()


def test_map_cohort_shares_ambiguous_reads_by_em(seqs, vocab):
    asvs = [seqs[0][:101], seqs[1][:101], seqs[0][:80], random_seq(101)]
    counts = np.array([[30, 10, 40, 5]])
    profiles, cands = map_cohort(asvs, counts, vocab, "prefix")
    p = profiles[0]
    assert [len(c) for c in cands] == [1, 1, 2, 0]
    assert sum(p.values()) == pytest.approx(80)    # the unmapped 5 reads are dropped
    assert p[0] == pytest.approx(60) and p[1] == pytest.approx(20)   # 40 ambiguous reads split 3:1


def test_pope_input_and_qc(seqs, vocab):
    arr = pope_input({2: 5.0, 0: 9.0, 1: 1.0})
    assert arr.shape == (512, 2) and arr[:3].tolist() == [[0, 9], [2, 5], [1, 1]] and not arr[3:].any()
    rows = qc_rows(["s1"], np.array([[6000, 4000]]), [{0: 6000.0}])
    assert rows[0]["frac_mapped"] == 0.6 and rows[0]["pass_depth"] and rows[0]["pass_mapping"]


def test_read_seqtab_reads_dada2_output(tmp_path):
    f = tmp_path / "seqtab.tsv"
    f.write_text("\tACGT\tGGCC\ns1\t3\t0\ns2\t1\t7\n")   # write.table(..., col.names=NA) layout
    samples, asvs, counts = read_seqtab(f)
    assert samples == ["s1", "s2"] and asvs == ["ACGT", "GGCC"] and counts.tolist() == [[3, 0], [1, 7]]
