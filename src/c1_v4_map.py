"""C1 step 2: map a cohort's denoised ASVs onto Pope's V4 vocabulary, and run the label-blind quality pass
(prereg/confirmatory_plan.md, "Mapping into both models").

Pope's 26,726 ASVs are the 140 nt that follow the 515F primer. Each cohort's ASVs (DADA2 output, primers removed) are
cut to that window by the route its registry entry names (src/c1_cohorts.py):

  start   the ASV begins just after 515F: the window is its first 140 nt (a leftover primer at the start is stripped)
  inside  515F sits inside the amplicon (V3-V4, 341F-805R): find the primer site, allowing up to 2 mismatches against
          the degenerate primer, and take the 140 nt after it
  prefix  the reads stop short of 140 nt (Jacobs 2016, 101 nt): the ASV matches every vocab entry that starts with it;
          ambiguous sets are shared out by EM, as in src/e8_metagenome_v4.py

Exact matches only. Unmatched ASVs are dropped from the Pope input but kept in the native table for Micro16S.

No disease labels are read. The QC table holds depth, mapped fraction and richness only.

Input: a DADA2 sequence table as TSV: one row per sample, first column the sample ID, one column per ASV sequence
       (R: write.table(seqtab.nochim, file, sep="\\t", quote=FALSE, col.names=NA)).
Output: data/processed/confirm/<cohort>_512.npy        (n, 512, 2) [vocab id, count], Pope's cohort format
        data/processed/confirm/<cohort>_samples.txt    row order of the above
        data/processed/confirm/<cohort>_native.npz     every ASV and its counts, for Micro16S
        results/c1_qc_<cohort>.csv                     per-sample depth, mapped fraction, richness, pass flags

Usage: python src/c1_v4_map.py --cohort zhou2018 --seqtab ~/confirm_work/zhou2018/seqtab.tsv
"""
import argparse
import collections
import csv
import sys

import numpy as np
import yaml

from _paths import PROCESSED, RESULTS, ROOT
from c1_cohorts import COHORTS
from e8_metagenome_v4 import em, load_vocab, revcomp

WINDOW = 140
PRIMER_515F = "GTGYCAGCMGCCGCGGTAA"           # Parada et al. 2016, as in the EMP protocol AGP used
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
         "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}
MIN_READS = 5000                               # per sample, after denoising
MIN_MAPPED_FRAC = 0.5                          # per sample
MIN_COHORT_MEDIAN_FRAC = 0.6                   # below this the cohort leaves the primary Pope analysis
OUT_DIR = PROCESSED / "confirm"


def primer_mismatches(seq, primer=PRIMER_515F):
    return sum(base not in IUPAC[p] for base, p in zip(seq, primer))


def find_primer(seq, primer=PRIMER_515F, max_mismatch=2):
    """End position of the best primer match (fewest mismatches, then leftmost), or None."""
    best = None
    for i in range(len(seq) - len(primer) + 1):
        mm = primer_mismatches(seq[i:i + len(primer)], primer)
        if mm <= max_mismatch and (best is None or mm < best[0]):
            best = (mm, i + len(primer))
            if mm == 0:
                break
    return None if best is None else best[1]


def v4_window(seq, route):
    """The part of an ASV to match against Pope's vocabulary, or None if the ASV misses the window."""
    seq = seq.upper()
    if route in ("start", "prefix"):
        if len(seq) >= len(PRIMER_515F) and primer_mismatches(seq[:len(PRIMER_515F)]) <= 2:
            seq = seq[len(PRIMER_515F):]                   # primer left on the read
        if len(seq) >= WINDOW:
            return seq[:WINDOW]
        return seq if route == "prefix" and seq else None
    if route == "inside":
        for s in (seq, revcomp(seq)):
            end = find_primer(s)
            if end is not None and len(s) - end >= WINDOW:
                return s[end:end + WINDOW]
        return None
    raise ValueError(route)


def pope_input(profile, k=512):
    """(k, 2) [vocab id, count], the k largest counts: the format of Pope's cohort arrays (as e8_t2d_analysis)."""
    arr = np.zeros((k, 2))
    top = sorted(profile.items(), key=lambda kv: -kv[1])[:k]
    for i, (a, c) in enumerate(top):
        arr[i] = (a, c)
    return arr


class Vocab:
    """Exact and prefix lookup into Pope's ASV list (vocab ID = list position)."""

    def __init__(self, seqs):
        self.seqs = seqs
        self.exact = {s[:WINDOW]: i for i, s in enumerate(seqs)}
        self._prefix = {}

    def lookup(self, window):
        """frozenset of vocab IDs consistent with the window (empty if none)."""
        if window is None:
            return frozenset()
        if len(window) >= WINDOW:
            i = self.exact.get(window[:WINDOW])
            return frozenset() if i is None else frozenset([i])
        L = len(window)
        if L not in self._prefix:
            d = collections.defaultdict(set)
            for i, s in enumerate(self.seqs):
                d[s[:L]].add(i)
            self._prefix[L] = {k: frozenset(v) for k, v in d.items()}
        return self._prefix[L].get(window, frozenset())


def read_seqtab(path):
    """(sample IDs, ASV sequences, counts (n_samples, n_asvs) int64)."""
    with open(path) as f:
        rows = list(csv.reader(f, delimiter="\t"))
    asvs = rows[0][1:]
    samples = [r[0] for r in rows[1:]]
    counts = np.array([[int(float(x)) for x in r[1:]] for r in rows[1:]], dtype=np.int64)
    assert counts.shape == (len(samples), len(asvs)), "ragged sequence table"
    return samples, asvs, counts


def map_cohort(asvs, counts, vocab, route):
    """Per-sample {vocab id: reads} after EM, and per-ASV candidate sets."""
    cands = [vocab.lookup(v4_window(s, route)) for s in asvs]
    profiles = []
    for row in counts:
        unique, ambiguous = collections.Counter(), collections.Counter()
        for j in np.flatnonzero(row):
            c = cands[j]
            if len(c) == 1:
                unique[next(iter(c))] += int(row[j])
            elif len(c) > 1:
                ambiguous[c] += int(row[j])
        profiles.append(em(unique, ambiguous) if ambiguous else {k: float(v) for k, v in unique.items()})
    return profiles, cands


def qc_rows(samples, counts, profiles):
    rows = []
    for s, row, prof in zip(samples, counts, profiles):
        reads, mapped = int(row.sum()), float(sum(prof.values()))
        frac = mapped / reads if reads else 0.0
        rows.append(dict(sample=s, reads=reads, mapped=round(mapped, 1), frac_mapped=round(frac, 4),
                         richness_native=int((row > 0).sum()), richness_vocab=sum(v >= 0.5 for v in prof.values()),
                         pass_depth=reads >= MIN_READS, pass_mapping=frac >= MIN_MAPPED_FRAC))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=sorted(COHORTS))
    ap.add_argument("--seqtab", required=True)
    ap.add_argument("--vocab-fasta", help="default: next to config.yaml's vocab_embeddings")
    a = ap.parse_args()
    cohort = COHORTS[a.cohort]
    if cohort.v4_route == "none":
        sys.exit(f"{a.cohort} has no V4 route: Micro16S only")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    fasta = a.vocab_fasta or (ROOT / cfg["paths"]["vocab_embeddings"]).with_name("seqs_.07_embed.fasta")
    vocab = Vocab(load_vocab(fasta))

    samples, asvs, counts = read_seqtab(a.seqtab)
    profiles, cands = map_cohort(asvs, counts, vocab, cohort.v4_route)
    rows = qc_rows(samples, counts, profiles)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"{a.cohort}_512.npy", np.stack([pope_input(p) for p in profiles]))
    (OUT_DIR / f"{a.cohort}_samples.txt").write_text("\n".join(samples) + "\n")
    np.savez_compressed(OUT_DIR / f"{a.cohort}_native.npz", samples=np.array(samples), asvs=np.array(asvs),
                        counts=counts, n_candidates=np.array([len(c) for c in cands]))
    qc = RESULTS / f"c1_qc_{a.cohort}.csv"
    with open(qc, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    frac = np.array([r["frac_mapped"] for r in rows])
    hit = np.array([len(c) > 0 for c in cands])
    read_share = counts[:, hit].sum() / max(counts.sum(), 1)
    print(f"{a.cohort}: {len(samples)} samples, {len(asvs):,} ASVs, {hit.mean():.1%} of ASVs and {read_share:.1%} of reads "
          f"map to Pope's vocabulary (median per sample {np.median(frac):.1%})")
    print(f"  pass depth >= {MIN_READS}: {sum(r['pass_depth'] for r in rows)}; pass mapping >= {MIN_MAPPED_FRAC:.0%}: "
          f"{sum(r['pass_mapping'] for r in rows)}; both: {sum(r['pass_depth'] and r['pass_mapping'] for r in rows)}")
    if np.median(frac) < MIN_COHORT_MEDIAN_FRAC:
        print(f"  FLAG: median mapped fraction below {MIN_COHORT_MEDIAN_FRAC:.0%}: Micro16S only in the primary analysis")
    print(f"  -> {OUT_DIR}/{a.cohort}_*.np[yz], {qc}")


if __name__ == "__main__":
    main()
