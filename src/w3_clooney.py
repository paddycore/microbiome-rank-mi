"""Week 3 (label-blind feasibility): can Clooney et al. 2021 (V3-V4) be mapped into Pope's V4 vocabulary?

Clooney 2021 (Gut; ENA PRJNA414072; Manitoba and Cork, adults, up to 3 visits, CD, UC and healthy) sequenced the
V3-V4 region (341F/805R, MiSeq 2 x 300). Pope's vocabulary is the 140 nt after 515F, which sits inside that amplicon,
so a merged V3-V4 ASV can be cut to the V4 window (src/c1_v4_map.py, route "inside"). Whether enough reads match
exactly is the open question; prereg-v2 adds Clooney as a confirmation cohort only if they do.

This check draws a random subset of runs by accession alone. ENA is asked only for file links, sizes, MD5s, read
counts and library layout/strategy: no sample title, alias or attribute, so nothing hints at a diagnosis, a site or a
person. No model is run.

Steps (each resumable):
  fetch    ENA run table of PRJNA414072, amplicon paired runs only, N runs drawn with default_rng(2026)
           -> <work>/runs.tsv; paired FASTQs -> <work>/fastq/ (MD5 checked)
  primers  orientation shares and primer offsets over the first 2,000 pairs (w3_zhou.primers with 341F/805R)
           -> results/w3/clooney_primers.csv
  trim     cutadapt, both orientations, primers anywhere near the start (w3_zhou.trim with 341F/805R)
           -> <work>/trimmed/fwd, <work>/trimmed/rev
           then: Rscript src/w3_zhou_dada2.R <work> <truncF> <truncR> <threads> 428      (428 = amplicon w/o primers)
  map      route "inside": find 515F in each merged ASV (either strand, <= 2 mismatches), take the next 140 nt,
           exact match -> results/w3/clooney_feasibility.csv (per run: non-chimeric pairs, pairs whose ASV holds the
           515F window, mapped pairs and fractions) and a summary line. Same bar as Zhou: median mapped fraction
           >= 0.60 for the cohort, and per run >= 0.50.

    python src/w3_clooney.py fetch --n 40
    python src/w3_clooney.py primers
    python src/w3_clooney.py trim
    Rscript src/w3_zhou_dada2.R ~/confirm_work/clooney2021_check <truncF> <truncR> 6 428
    python src/w3_clooney.py map
"""
import argparse
import csv
import io
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from c1_cohorts import download
import w3_zhou as wz
from c1_v4_map import MIN_MAPPED_FRAC, Vocab, map_cohort, read_seqtab, v4_window
from e8_metagenome_v4 import load_vocab
from w3_zhou import ENA_API, out, run_of, vocab_fasta

PROJECT = "PRJNA414072"
PRIMER_341F = "CCTACGGGNGGCWGCAG"
PRIMER_805R = "GACTACHVGGGTATCTAATCC"
FIELDS = ("run_accession,library_layout,library_strategy,instrument_model,read_count,base_count,fastq_ftp,fastq_md5,"
          "fastq_bytes")
MIN_COHORT_MEDIAN_FRAC = 0.60
SEED = 2026
DEFAULT_WORK = Path.home() / "confirm_work" / "clooney2021_check"


def ena_table(timeout=120):
    query = urllib.parse.urlencode({"accession": PROJECT, "result": "read_run", "fields": FIELDS, "format": "tsv",
                                    "limit": 0})
    with urllib.request.urlopen(f"{ENA_API}?{query}", timeout=timeout) as r:
        return r.read().decode()


def eligible(table_text):
    """Amplicon, paired, two FASTQs, reads > 0; sorted by accession so the draw does not depend on ENA's order."""
    rows = [r for r in csv.DictReader(io.StringIO(table_text), delimiter="\t")
            if r["library_strategy"] == "AMPLICON" and r["library_layout"] == "PAIRED"
            and len([u for u in r["fastq_ftp"].split(";") if u]) == 2 and int(r["read_count"] or 0) > 0]
    return sorted(rows, key=lambda r: r["run_accession"])


def draw(rows, n, seed=SEED):
    pick = np.sort(np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False))
    return [rows[i] for i in pick]


def fetch(work, n):
    text = ena_table()
    rows = eligible(text)
    keep = draw(rows, n)
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "runs.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS.split(","), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)
    total = len(list(csv.DictReader(io.StringIO(text), delimiter="\t")))
    gb = sum(int(b) for r in keep for b in r["fastq_bytes"].split(";") if b) / 1e9
    reads = np.array([int(r["read_count"]) for r in keep])
    print(f"{PROJECT}: {total} runs, {len(rows)} paired amplicon runs; drew {len(keep)} (seed {SEED}): "
          f"median {np.median(reads):,.0f} read pairs, {gb:.2f} GB")
    bad = download(work / "runs.tsv")
    if bad:
        raise SystemExit(f"{len(bad)} FASTQs failed their MD5 check; run fetch again")


def primers(work):
    wz.primers(work, fwd=PRIMER_341F, rev=PRIMER_805R, name="clooney")


def trim(work, no_primers=False, cores=0):
    wz.trim(work, no_primers, cores, fwd=PRIMER_341F, rev=PRIMER_805R)


def map_runs(work, fasta=None):
    samples, asvs, counts = read_seqtab(work / "seqtab.tsv")
    samples = [run_of(s) for s in samples]
    vocab = Vocab(load_vocab(fasta or vocab_fasta()))
    profiles, cands = map_cohort(asvs, counts, vocab, "inside")
    has_window = np.array([v4_window(s, "inside") is not None for s in asvs])
    hit = np.array([len(c) > 0 for c in cands])
    rows = []
    for s, row, prof in zip(samples, counts, profiles):
        reads, mapped = int(row.sum()), float(sum(prof.values()))
        rows.append({"run": s, "nonchim_pairs": reads, "pairs_with_v4_window": int(row[has_window].sum()),
                     "mapped_pairs": round(mapped, 1), "frac_window": round(row[has_window].sum() / reads, 4) if reads else 0,
                     "frac_mapped": round(mapped / reads, 4) if reads else 0.0,
                     "pass_frac": bool(reads and mapped / reads >= MIN_MAPPED_FRAC)})
    path = out("clooney_feasibility.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    frac = np.array([r["frac_mapped"] for r in rows])
    win = np.array([r["frac_window"] for r in rows])
    mapped = np.array([r["mapped_pairs"] for r in rows])
    print(f"{len(samples)} runs, {len(asvs):,} ASVs: {has_window.mean():.1%} of ASVs hold the 515F window, "
          f"{hit.mean():.1%} map exactly; {counts[:, hit].sum() / max(counts.sum(), 1):.1%} of reads map")
    print(f"per run: median share of pairs with the window {np.median(win):.3f}; median mapped fraction "
          f"{np.median(frac):.3f} (min {frac.min():.3f}); runs with fraction >= {MIN_MAPPED_FRAC:.2f}: "
          f"{int((frac >= MIN_MAPPED_FRAC).sum())}; median mapped pairs {np.median(mapped):,.0f}")
    verdict = "FEASIBLE" if np.median(frac) >= MIN_COHORT_MEDIAN_FRAC else "NOT FEASIBLE"
    print(f"{verdict}: median mapped fraction {'>=' if verdict == 'FEASIBLE' else '<'} {MIN_COHORT_MEDIAN_FRAC:.2f}")
    print(f"-> {path}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "primers", "trim", "map"])
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--no-primers", action="store_true")
    ap.add_argument("--cores", type=int, default=0)
    ap.add_argument("--vocab-fasta", type=Path)
    a = ap.parse_args()
    work = a.work.expanduser()
    if a.step == "fetch":
        fetch(work, a.n)
    elif a.step == "primers":
        primers(work)
    elif a.step == "trim":
        trim(work, a.no_primers, a.cores)
    else:
        map_runs(work, a.vocab_fasta)


if __name__ == "__main__":
    main()
