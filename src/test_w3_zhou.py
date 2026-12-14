"""Tests for the label-blind Zhou helpers in src/w3_zhou.py (run: pytest src/test_w3_zhou.py)."""
import numpy as np
import pytest

import w3_zhou as wz


def test_run_list_hash_and_size():
    ids = wz.run_ids()
    assert len(ids) == 95 and all(i.startswith("ERR") for i in ids)


def test_top_k_breaks_ties_by_vocab_id():
    arr = wz.top_k({7: 5.0, 3: 5.0, 9: 8.0, 1: 1.0}, k=3)
    assert arr.tolist() == [[9, 8], [3, 5], [7, 5]]


def test_top_k_pads_with_zeros():
    arr = wz.top_k({4: 2.0}, k=5)
    assert arr.shape == (5, 2) and arr[1:].sum() == 0


def test_run_of():
    assert wz.run_of("ERR2061281_1.fastq.gz") == "ERR2061281" and wz.run_of("ERR2061281") == "ERR2061281"


def test_select_runs_checks_presence_and_layout():
    head = "run_accession\tlibrary_layout\tfastq_ftp\n"
    ok = head + "A\tPAIRED\tx/A_1.fastq.gz;x/A_2.fastq.gz\nB\tPAIRED\tx/B_1.fastq.gz;x/B_2.fastq.gz\nC\tSINGLE\tx/C.fastq.gz\n"
    assert [r["run_accession"] for r in wz.select_runs(ok, ["B", "A"])] == ["B", "A"]
    with pytest.raises(SystemExit):
        wz.select_runs(ok, ["A", "Z"])
    with pytest.raises(SystemExit):
        wz.select_runs(ok, ["C"])


def test_qc_table_counts_missing_runs_as_failed():
    counts = np.array([[6000, 4000], [100, 0]])
    profiles = [{0: 9000.0}, {0: 100.0}]
    rows = wz.qc_table(["A", "B", "C"], ["A", "B"], counts, profiles)
    assert [r["pass"] for r in rows] == [True, False, False]
    assert rows[2]["in_seqtab"] is False and rows[2]["frac_mapped"] == 0.0
    assert rows[0]["frac_mapped"] == 0.9
