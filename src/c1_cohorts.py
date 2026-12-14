"""C1 step 1: registry of the confirmatory IBD 16S cohorts and their raw-read run tables (prereg/confirmatory_plan.md).

The registry fixes, before any cohort is scored, which public studies enter the confirmatory test, how their reads are
mapped, and which tier they belong to. `--runs` asks ENA for each study's run table (run, sample, layout, read count,
FASTQ links and MD5s); `--download` fetches the FASTQs and checks every MD5.

Label-blind: this step writes no disease labels. ENA's sample_title can hint at a diagnosis, so it is not requested; the
diagnosis metadata are joined only at unblinding.

Output: data/raw/confirm/<cohort>/runs.tsv and, with --download, data/raw/confirm/<cohort>/fastq/*.fastq.gz
(data/raw/ is git-ignored).

Usage: python src/c1_cohorts.py --list
       python src/c1_cohorts.py --runs                       (all primary cohorts)
       python src/c1_cohorts.py --runs --download --cohorts zhou2018 jacobs2016
"""
import argparse
import csv
import hashlib
import io
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from _paths import ROOT

CONFIRM_DIR = ROOT / "data" / "raw" / "confirm"
ENA_FIELDS = "run_accession,sample_accession,library_layout,instrument_model,read_count,base_count,fastq_ftp,fastq_md5,fastq_bytes"
ENA_API = "https://www.ebi.ac.uk/ena/portal/api/filereport"


@dataclass(frozen=True)
class Cohort:
    name: str
    paper: str
    accession: str                  # ENA/SRA project
    region: str                     # amplified region
    read_layout: str                # what the reads cover, for the V4 mapping route
    v4_route: str                   # "start": reads begin at 515F; "inside": 515F sits inside the amplicon;
                                    # "prefix": reads begin at 515F but are shorter than 140 nt; "none": Micro16S only
    tier: str                       # primary | optional | secondary
    notes: str = ""


COHORTS = {c.name: c for c in [
    Cohort("risk_gevers2014", "Gevers et al. 2014, Cell Host Microbe", "PRJNA237362", "V4 515F/806R",
           "MiSeq 2x175, stitched", "start", "primary",
           "Stool primary; rectal biopsies run as a secondary fold. Controls are symptomatic non-IBD. Also PRJNA205152."),
    Cohort("zhou2018", "Zhou et al. 2018, Gastroenterology", "PRJEB22028", "V4 515F/806R",
           "MiSeq 2x250 (BGI)", "start", "primary", "Chinese adults; check the Pope-vocabulary mapping rate first."),
    Cohort("jacobs2016", "Jacobs et al. 2016, Cell Mol Gastroenterol Hepatol", "PRJNA324147", "V4 F515/R806",
           "HiSeq 2000, 101 nt from the 5' end", "prefix", "primary", "IBD families; controls are healthy relatives."),
    Cohort("clooney2021", "Clooney et al. 2021, Gut", "PRJNA414072", "V3-V4 341F/805R",
           "MiSeq 2x300, merged", "inside", "primary",
           "Two sites (Manitoba, Cork) in one project; split by site at unblinding. Same lab and provider for both."),
    Cohort("forbes2018", "Forbes et al. 2018, Microbiome", "", "V4 515F/806R",
           "MiSeq 2x300", "start", "optional", "Accession not given in the paper: find it on SRA or drop the cohort."),
]}


def ena_runs(accession, timeout=60):
    """ENA run table for one project as a list of dicts."""
    query = urllib.parse.urlencode({"accession": accession, "result": "read_run", "fields": ENA_FIELDS,
                                    "format": "tsv", "limit": 0})
    with urllib.request.urlopen(f"{ENA_API}?{query}", timeout=timeout) as r:
        text = r.read().decode()
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def write_runs(cohort):
    if not cohort.accession:
        print(f"{cohort.name:18s} no accession yet, skipped")
        return None
    rows = ena_runs(cohort.accession)
    out = CONFIRM_DIR / cohort.name / "runs.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ENA_FIELDS.split(","), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    reads = sum(int(r["read_count"] or 0) for r in rows)
    print(f"{cohort.name:18s} {cohort.accession:12s} {len(rows):5d} runs  {reads / 1e6:8.1f} M reads -> {out}")
    return out


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fastq_jobs(runs_tsv):
    """(url, expected md5, local path) for every FASTQ in a run table."""
    jobs = []
    with open(runs_tsv) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            urls, sums = row["fastq_ftp"].split(";"), row["fastq_md5"].split(";")
            for url, s in zip(urls, sums):
                if url:
                    jobs.append(("https://" + url, s, runs_tsv.parent / "fastq" / Path(url).name))
    return jobs


def download(runs_tsv, retries=4):
    """Fetch missing or corrupt FASTQs; resumable (a file whose MD5 matches is skipped)."""
    bad = []
    for url, expected, dest in fastq_jobs(runs_tsv):
        if dest.exists() and md5(dest) == expected:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(retries):
            try:
                urllib.request.urlretrieve(url, dest)
                break
            except OSError as e:
                print(f"  retry {attempt + 1}/{retries} {dest.name}: {e}")
                time.sleep(2 ** attempt)
        if not dest.exists() or md5(dest) != expected:
            bad.append(dest.name)
    print(f"{runs_tsv.parent.name}: {'all MD5s match' if not bad else f'{len(bad)} files failed: {bad[:5]}'}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--runs", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--cohorts", nargs="*", help="default: every primary cohort")
    a = ap.parse_args()
    names = a.cohorts or [n for n, c in COHORTS.items() if c.tier == "primary"]
    if a.list:
        for c in COHORTS.values():
            print(f"{c.name:18s} {c.tier:9s} {c.accession or '?':12s} {c.region:16s} route={c.v4_route:7s} {c.paper}")
    for n in names:
        if a.runs:
            write_runs(COHORTS[n])
        if a.download:
            download(CONFIRM_DIR / n / "runs.tsv")


if __name__ == "__main__":
    main()
