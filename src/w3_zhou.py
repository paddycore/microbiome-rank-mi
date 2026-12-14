"""Week 3 (label-blind set-up): Zhou et al. 2018 adult stool, CD vs healthy, as the confirmation cohort for prereg-v2.

Nothing here reads, downloads or derives a diagnosis. The 95 run accessions (50 CD + 45 HC) are the accession-only
list in prereg/zhou_run_ids.txt (drafted on codex/zhou-external-validation-plan); its SHA-256 is checked before any
use. ENA is asked only for file links, sizes, MD5s and read counts: no sample titles or aliases, which can hint at a
diagnosis. No AUROC is computed on Zhou until prereg-v2 is locked; the scoring key is joined once, after that.

Steps (each resumable, each writes only label-free tables):
  fetch    ENA run table of PRJEB22028 cut to the 95 runs -> <work>/runs.tsv; paired FASTQs -> <work>/fastq/, MD5s
           checked (a file whose MD5 matches is skipped)
  primers  per run, over the first 2,000 read pairs: share in forward orientation (515F in R1, 806R in R2, within
           the first 30 nt, <= 2 mismatches), in reversed orientation, neither, the commonest primer offsets (inline
           barcodes) and read lengths -> results/w3/zhou_primers.csv
  trim     cutadapt, both orientations, primers found anywhere near the start (so inline barcodes go with them):
           -> <work>/trimmed/fwd and <work>/trimmed/rev (rev pairs swapped so _1 starts after 515F); pairs with
           neither layout dropped. Zhou's reads carry fixed barcodes (515F at R1 offset 7, 806R at R2 offset 11) and
           about 27% of pairs are reversed.
  map      DADA2 sequence table (src/w3_zhou_dada2.R) -> Pope's vocabulary: the first 140 nt after 515F, exact match,
           counts of ASVs with the same token summed; the prereg's QC (>= 3,000 mapped pairs, mapped fraction >= 0.50;
           cohort stops if the median over the 95 runs, failed runs as 0, is < 0.60); top 512 tokens by count, ties
           by ascending vocab ID -> <work>/zhou2018_512.npy (+ _runs.txt), results/w3/zhou_qc.csv
  states   every hidden state of the 12 bodies (ens1..10, pre120, pre0) for the QC-passing runs, as e5_states.py
           stores them -> <work>/features/e5_<model>_zhou2018.npz; SHA-256 of inputs and features ->
           results/w3/zhou_digests.txt

<work> defaults to ~/confirm_work/zhou2018: raw reads are large and not ours to commit, and it keeps the download
out of every checkout of the repository.

    python src/w3_zhou.py fetch
    python src/w3_zhou.py primers
    python src/w3_zhou.py trim
    Rscript src/w3_zhou_dada2.R ~/confirm_work/zhou2018 <truncF> <truncR>     # writes <work>/seqtab.tsv
    python src/w3_zhou.py map
    python src/w3_zhou.py states
"""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from _paths import RESULTS, ROOT
from c1_cohorts import download
from c1_v4_map import (MIN_MAPPED_FRAC, PRIMER_515F, Vocab, map_cohort, primer_mismatches, read_seqtab)
from e8_metagenome_v4 import load_vocab

PROJECT = "PRJEB22028"
RUN_LIST = ROOT / "prereg" / "zhou_run_ids.txt"
RUN_LIST_SHA256 = "5800dbd2bde63afe0829a61b5d1bf28a4883ee9e68766bbdeac23c63ced61b61"
PRIMER_806R = "GGACTACNVGGGTWTCTAAT"           # Apprill et al. 2015, the EMP reverse primer
ENA_API = "https://www.ebi.ac.uk/ena/portal/api/filereport"
ENA_FIELDS = "run_accession,library_layout,instrument_model,read_count,base_count,fastq_ftp,fastq_md5,fastq_bytes"
MIN_MAPPED_PAIRS = 3000      # prereg-v2 draft: mapped read pairs before the 512-token cap (codex draft: 5,000; lowered
                             # after the label-blind depth check, where every run had >= 3,319; 5,000 is a sensitivity)
MIN_COHORT_MEDIAN_FRAC = 0.60
K = 512
COHORT = "zhou2018"
OUT = RESULTS / "w3"
DEFAULT_WORK = Path.home() / "confirm_work" / "zhou2018"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_ids():
    """The 95 accessions, after checking the list is the one the draft prereg hashed."""
    got = sha256(RUN_LIST)
    if got != RUN_LIST_SHA256:
        raise SystemExit(f"{RUN_LIST} SHA-256 {got} differs from the prereg's {RUN_LIST_SHA256}")
    ids = [line.strip() for line in RUN_LIST.read_text().splitlines() if line.strip()]
    assert len(ids) == len(set(ids)) == 95, "expected 95 unique run accessions"
    return ids


def out(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


# --- fetch ----------------------------------------------------------------------------------------------------

def ena_table(timeout=120):
    query = urllib.parse.urlencode({"accession": PROJECT, "result": "read_run", "fields": ENA_FIELDS,
                                    "format": "tsv", "limit": 0})
    with urllib.request.urlopen(f"{ENA_API}?{query}", timeout=timeout) as r:
        return r.read().decode()


def select_runs(table_text, ids):
    """Rows of the ENA table for our runs, in run-list order. Every run must be there, paired, with two FASTQs."""
    rows = {r["run_accession"]: r for r in csv.DictReader(io.StringIO(table_text), delimiter="\t")}
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} runs not in ENA's {PROJECT} table: {missing[:5]}")
    keep = [rows[i] for i in ids]
    bad = [r["run_accession"] for r in keep
           if r["library_layout"] != "PAIRED" or len([u for u in r["fastq_ftp"].split(";") if u]) != 2]
    if bad:
        raise SystemExit(f"{len(bad)} runs are not paired with two FASTQs: {bad[:5]}")
    return keep


def fetch(work):
    ids = run_ids()
    keep = select_runs(ena_table(), ids)
    work.mkdir(parents=True, exist_ok=True)
    runs = work / "runs.tsv"
    with open(runs, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ENA_FIELDS.split(","), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)
    gb = sum(int(b) for r in keep for b in r["fastq_bytes"].split(";") if b) / 1e9
    reads = sum(int(r["read_count"] or 0) for r in keep)
    print(f"{len(keep)} runs, {reads / 1e6:.1f} M read pairs, {gb:.2f} GB of FASTQ -> {runs}")
    bad = download(runs)
    if bad:
        raise SystemExit(f"{len(bad)} FASTQs failed their MD5 check; run fetch again")


# --- primers --------------------------------------------------------------------------------------------------

def read_fastq(path, n):
    """First n reads' sequences."""
    with gzip.open(path, "rt") as f:
        return [rec[1].strip() for rec in itertools.islice(zip(*[f] * 4), n)]


def fastq_pairs(work):
    with open(work / "runs.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            r1, r2 = sorted(Path(u).name for u in r["fastq_ftp"].split(";") if u)
            yield r["run_accession"], work / "fastq" / r1, work / "fastq" / r2


def primer_offset(seq, primer, window=30, max_mismatch=2):
    """Start of the best match of primer within the first `window` + len(primer) bases, or -1."""
    best, pos = max_mismatch + 1, -1
    for i in range(min(window, len(seq) - len(primer)) + 1):
        mm = primer_mismatches(seq[i:i + len(primer)], primer)
        if mm < best:
            best, pos = mm, i
            if mm == 0:
                break
    return pos


def orientation_table(s1, s2, fwd, rev):
    """Shares of pairs in forward (fwd in R1, rev in R2) and reversed orientation, and the commonest offsets."""
    f = [(primer_offset(a, fwd), primer_offset(b, rev)) for a, b in zip(s1, s2)]
    r = [(primer_offset(a, rev), primer_offset(b, fwd)) for a, b in zip(s1, s2)]
    isf = np.array([x >= 0 and y >= 0 for x, y in f])
    isr = np.array([x >= 0 and y >= 0 for x, y in r]) & ~isf
    mode = lambda v: int(np.bincount(v).argmax()) if len(v) else -1
    return {"forward": round(float(isf.mean()), 4), "reversed": round(float(isr.mean()), 4),
            "neither": round(float(1 - isf.mean() - isr.mean()), 4),
            "fwd_r1_offset": mode(np.array([x for (x, _), k in zip(f, isf) if k])),
            "fwd_r2_offset": mode(np.array([y for (_, y), k in zip(f, isf) if k])),
            "rev_r1_offset": mode(np.array([x for (x, _), k in zip(r, isr) if k])),
            "rev_r2_offset": mode(np.array([y for (_, y), k in zip(r, isr) if k])),
            "r1_len_median": int(np.median([len(x) for x in s1])) if s1 else 0,
            "r2_len_median": int(np.median([len(x) for x in s2])) if s2 else 0}


def primers(work, n=2000, fwd=PRIMER_515F, rev=PRIMER_806R, name="zhou"):
    """Primer layout per run: orientation shares and primer offsets (inline barcodes or pads before the primer)."""
    rows = []
    for run, f1, f2 in fastq_pairs(work):
        s1, s2 = read_fastq(f1, n), read_fastq(f2, n)
        rows.append({"run": run, "reads_checked": len(s1), **orientation_table(s1, s2, fwd, rev)})
    path = out(f"{name}_primers.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in list(rows[0])[2:]:
        v = np.array([r[k] for r in rows], dtype=float)
        print(f"{k:14s} median {np.median(v):.3f}  min {v.min():.3f}  max {v.max():.3f}")
    print(f"-> {path}")


# --- trim -----------------------------------------------------------------------------------------------------

def cutadapt(args):
    return subprocess.run([shutil.which("cutadapt") or "cutadapt", *map(str, args)], capture_output=True, text=True,
                          check=True).stdout


def trim(work, no_primers=False, cores=0, fwd=PRIMER_515F, rev=PRIMER_806R):
    """Both orientations. Primers are searched anywhere near the read start (regular 5' adapters, full-length overlap,
    cutadapt's default 10% errors), so a fixed inline barcode before them is removed with them.
      pass 1  fwd primer in R1 and rev primer in R2           -> trimmed/fwd/<run>_1, _2
      pass 2  on the pairs pass 1 left: rev in R1, fwd in R2   -> trimmed/rev/<run>_1 (from R2), _2 (from R1),
              swapped so that _1 always starts after the forward primer
    Pairs with neither layout are dropped. DADA2 learns errors separately for fwd and rev (src/w3_zhou_dada2.R)."""
    root = work / "trimmed"
    dirs = {k: root / k for k in ("fwd", "rev", "tmp")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    ov = min(len(fwd), len(rev))
    for run, f1, f2 in fastq_pairs(work):
        a1, a2 = dirs["fwd"] / f"{run}_1.fastq.gz", dirs["fwd"] / f"{run}_2.fastq.gz"
        b1, b2 = dirs["rev"] / f"{run}_1.fastq.gz", dirs["rev"] / f"{run}_2.fastq.gz"
        if all(p.exists() for p in (a1, a2, b1, b2)):
            continue
        if no_primers:
            a1.symlink_to(f1.resolve())
            a2.symlink_to(f2.resolve())
            continue
        u1, u2 = dirs["tmp"] / f"{run}_u1.fastq.gz", dirs["tmp"] / f"{run}_u2.fastq.gz"
        pa1, pa2, pb1, pb2 = (Path(str(p) + ".part.gz") for p in (a1, a2, b1, b2))
        log1 = cutadapt(["-g", fwd, "-G", rev, "-O", ov, "--pair-filter=any", "-j", cores,
                         "--untrimmed-output", u1, "--untrimmed-paired-output", u2, "-o", pa1, "-p", pa2, f1, f2])
        log2 = cutadapt(["-g", rev, "-G", fwd, "-O", ov, "--pair-filter=any", "--discard-untrimmed", "-j", cores,
                         "-o", pb2, "-p", pb1, u1, u2])
        for p, q in ((pa1, a1), (pa2, a2), (pb1, b1), (pb2, b2)):
            p.rename(q)
        u1.unlink()
        u2.unlink()
        with open(work / "cutadapt.log", "a") as f:
            f.write(f"## {run} forward\n{log1}\n## {run} reversed\n{log2}\n")
    print(f"-> {root}/fwd, {root}/rev ({'linked, no trimming' if no_primers else 'log in ' + str(work / 'cutadapt.log')})")


# --- map ------------------------------------------------------------------------------------------------------

def top_k(profile, k=K):
    """(k, 2) [vocab id, count]: the k largest counts, ties by ascending vocab ID (the prereg's rule)."""
    arr = np.zeros((k, 2))
    top = sorted(profile.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    for i, (a, c) in enumerate(top):
        arr[i] = (a, c)
    return arr


def vocab_fasta():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    return (ROOT / cfg["paths"]["vocab_embeddings"]).with_name("seqs_.07_embed.fasta")


def qc_table(ids, samples, counts, profiles):
    """One row per run of the list, in list order; a run DADA2 lost is a failed run with zeros."""
    by = {s: (row, p) for s, row, p in zip(samples, counts, profiles)}
    rows = []
    for run in ids:
        row, prof = by.get(run, (np.zeros(1, dtype=np.int64), {}))
        reads, mapped = int(row.sum()), float(sum(prof.values()))
        frac = mapped / reads if reads else 0.0
        rows.append({"run": run, "in_seqtab": run in by, "nonchim_pairs": reads, "mapped_pairs": round(mapped, 1),
                     "frac_mapped": round(frac, 4), "richness_native": int((row > 0).sum()),
                     "richness_vocab": sum(v >= 0.5 for v in prof.values()),
                     "pass": bool(mapped >= MIN_MAPPED_PAIRS and frac >= MIN_MAPPED_FRAC)})
    return rows


def run_of(sample):
    """DADA2 sample names come from the FASTQ names (ERRxxxxxxx_1.fastq.gz -> ERRxxxxxxx)."""
    return sample.split("_")[0].split(".")[0]


def map_runs(work, fasta=None):
    ids = run_ids()
    samples, asvs, counts = read_seqtab(work / "seqtab.tsv")
    samples = [run_of(s) for s in samples]
    unknown = sorted(set(samples) - set(ids))
    assert not unknown, f"sequence table has runs outside the list: {unknown[:5]}"
    vocab = Vocab(load_vocab(fasta or vocab_fasta()))
    profiles, cands = map_cohort(asvs, counts, vocab, "start")
    rows = qc_table(ids, samples, counts, profiles)
    path = out("zhou_qc.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = dict(zip(samples, profiles))
    kept = [r["run"] for r in rows if r["pass"]]
    arr = np.stack([top_k(by[r]) for r in kept]) if kept else np.zeros((0, K, 2))
    np.save(work / f"{COHORT}_512.npy", arr)
    (work / f"{COHORT}_runs.txt").write_text("".join(f"{r}\n" for r in kept))

    frac = np.array([r["frac_mapped"] for r in rows])
    hit = np.array([len(c) > 0 for c in cands])
    med = float(np.median(frac))
    print(f"{len(samples)} of {len(ids)} runs in the sequence table; {len(asvs):,} ASVs, {hit.mean():.1%} of ASVs and "
          f"{counts[:, hit].sum() / max(counts.sum(), 1):.1%} of reads map to Pope's vocabulary")
    print(f"median mapped fraction over the {len(ids)} runs (failed = 0): {med:.3f}; "
          f"pass (>= {MIN_MAPPED_PAIRS} mapped pairs and >= {MIN_MAPPED_FRAC:.2f}): {len(kept)}")
    mp = np.array([r["mapped_pairs"] for r in rows])
    ok = frac >= MIN_MAPPED_FRAC
    print("runs passing at other mapped-pair floors (fraction >= 0.50; label-blind, for setting the floor): " +
          ", ".join(f"{fl:,}: {int((ok & (mp >= fl)).sum())}" for fl in (1000, 2000, 3000, 5000)))
    if med < MIN_COHORT_MEDIAN_FRAC:
        print(f"STOP: median mapped fraction below {MIN_COHORT_MEDIAN_FRAC:.2f}: the prereg ends the primary analysis "
              f"here (report feasibility)")
    print(f"-> {path}, {work}/{COHORT}_512.npy")
    return rows


# --- states ---------------------------------------------------------------------------------------------------

def states(work, models=None):
    import torch
    import e5_states
    import pope_model as pm

    arr = np.load(work / f"{COHORT}_512.npy")
    runs = (work / f"{COHORT}_runs.txt").read_text().split()
    assert len(runs) == len(arr) > 0, "run map first"
    ids, _ = pm.pope_order(arr)
    table = pm.input_table()
    feat = work / "features"
    feat.mkdir(parents=True, exist_ok=True)
    digests = [f"prereg/zhou_run_ids.txt  {sha256(RUN_LIST)}", f"{COHORT}_512.npy  {sha256(work / f'{COHORT}_512.npy')}",
               f"{COHORT}_runs.txt  {sha256(work / f'{COHORT}_runs.txt')}"]
    for name, load in e5_states.models().items():
        if models and name not in models:
            continue
        path = feat / f"e5_{name}_{COHORT}.npz"
        if not path.exists():
            model = load()
            body = model.electra if hasattr(model, "electra") else model
            with torch.no_grad():
                cls, mean = pm.all_layer_features(body, ids, table)
            np.savez_compressed(path, cls=cls.astype(np.float16), mean=mean.astype(np.float16), runs=np.array(runs))
            print(f"{name:7s} n={len(runs)}", flush=True)
        digests.append(f"features/{path.name}  {sha256(path)}")
    out("zhou_digests.txt").write_text("\n".join(digests) + "\n")
    print(f"-> {feat}, {out('zhou_digests.txt')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "primers", "trim", "map", "states"])
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--vocab-fasta", type=Path)
    ap.add_argument("--no-primers", action="store_true", help="trim: reads carry no primers, link them as-is")
    ap.add_argument("--cores", type=int, default=0, help="trim: cutadapt -j (0 = all)")
    ap.add_argument("--models", nargs="*", help="states: a subset of the 12 bodies (default all)")
    a = ap.parse_args()
    work = a.work.expanduser()
    if a.step == "fetch":
        fetch(work)
    elif a.step == "primers":
        primers(work)
    elif a.step == "trim":
        trim(work, a.no_primers, a.cores)
    elif a.step == "map":
        map_runs(work, a.vocab_fasta)
    else:
        states(work, a.models)


if __name__ == "__main__":
    main()
