"""Tests for the label-blind Clooney feasibility helpers in src/w3_clooney.py (run: pytest src/test_w3_clooney.py)."""
import w3_clooney as wc

TABLE = ("run_accession\tlibrary_layout\tlibrary_strategy\tread_count\tfastq_ftp\n"
         "SRR3\tPAIRED\tAMPLICON\t100\tx/SRR3_1.fastq.gz;x/SRR3_2.fastq.gz\n"
         "SRR1\tPAIRED\tAMPLICON\t100\tx/SRR1_1.fastq.gz;x/SRR1_2.fastq.gz\n"
         "SRR2\tSINGLE\tAMPLICON\t100\tx/SRR2.fastq.gz\n"
         "SRR4\tPAIRED\tWGS\t100\tx/SRR4_1.fastq.gz;x/SRR4_2.fastq.gz\n"
         "SRR5\tPAIRED\tAMPLICON\t0\tx/SRR5_1.fastq.gz;x/SRR5_2.fastq.gz\n"
         "SRR6\tPAIRED\tAMPLICON\t50\tx/SRR6_1.fastq.gz;x/SRR6_2.fastq.gz\n")


def test_eligible_keeps_paired_amplicon_runs_sorted():
    assert [r["run_accession"] for r in wc.eligible(TABLE)] == ["SRR1", "SRR3", "SRR6"]


def test_draw_is_reproducible_and_independent_of_table_order():
    rows = wc.eligible(TABLE)
    a = [r["run_accession"] for r in wc.draw(rows, 2)]
    shuffled = TABLE.splitlines()
    b = [r["run_accession"] for r in wc.draw(wc.eligible("\n".join([shuffled[0]] + shuffled[1:][::-1]) + "\n"), 2)]
    assert a == b and len(set(a)) == 2
    assert len(wc.draw(rows, 10)) == 3
