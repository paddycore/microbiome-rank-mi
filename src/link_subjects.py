"""Link each row of Pope et al.'s HMP2 and Halfvarson arrays to a public sample ID and patient (subject) ID.

Pope et al. (Dryad) ship the cohorts as bare arrays with no sample names. They took them from Tataru & David (2020,
PLoS Comput Biol, github.com/MaudeDavidLab/gut_microbiome_embeddings), whose per-sample tables are public at
http://files.cgrb.oregonstate.edu/David_Lab/microbiome_embeddings/data/ :

  halfvarson/seqtab.txt, halfvarson/mapping.txt (column `patientnumber`; 564 CD/UC/HC samples from 118 patients),
  halfvarson/embed_2/best_hits.tsv, IBD_huttenhower/seqtab_final.txt, IBD_huttenhower/mapping.txt (197 samples
  after Tataru's filters), IBD_huttenhower/embed/best_hits.tsv (or the BLAST output named in --hits).

Rows are matched BY CONTENT, not by assumed order: each Pope row's taxa (vocab IDs in abundance order, from Pope's
array or from the `ids` saved with E4's predictions) are compared with each Tataru sample's taxa after mapping its
ASVs to vocab IDs through best_hits. A row is linked only if its best match is unique, one-to-one and agrees on the
IBD label; otherwise the script stops and reports. The subject column is taken from the mapping file (Halfvarson:
`patientnumber`; HMP2: the first of SUBJECT_COLUMNS present), or from --subject-map (sample_id,subject_id CSV, e.g.
built from ibdmdb.org's hmp2_metadata.csv) when the mapping file has none.

    python src/link_subjects.py hv   --seqtab DIR/halfvarson/seqtab.txt --mapping DIR/halfvarson/mapping.txt \
                                     --hits DIR/halfvarson/embed_2/best_hits.tsv
    python src/link_subjects.py hmp2 --seqtab DIR/IBD_huttenhower/seqtab_final.txt \
                                     --mapping DIR/IBD_huttenhower/mapping.txt --hits DIR/IBD_huttenhower/embed/best_hits.tsv

Writes data/subjects/<cohort>_subjects.csv (row, sample_id, subject_id, label, match_jaccard, runner_up_jaccard).
Only public identifiers are written.
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

from _paths import RESULTS
from cluster_boot import SUBJECTS

SUBJECT_COLUMNS = ["patientnumber", "host_subject_id", "Participant ID", "participant_id", "subject_id",
                   "subject", "Subject", "host_id", "patient_id"]
DIAG_COLUMNS = ["diagnosis_full", "visit_study_disease_name", "diagnosis"]
POS = {"CD", "UC", "IBD", "crohn's disease", "ulcerative colitis"}
TOP = 64            # compare the K most abundant taxa: robust to the 512-token cap and to tie order
MIN_JACCARD = 0.8   # a link needs at least this overlap ...
MIN_MARGIN = 0.2    # ... and must beat the runner-up by this much
VOCAB_SIZE = 26726  # tokens >= this are mask / [CLS] / padding (pope_model.py)


def pope_rows(cohort):
    """List of vocab-ID arrays (most abundant first) per Pope row, and the labels, from E4's saved predictions."""
    z = np.load(RESULTS / "preds" / f"e4_sorted_r0_{cohort}.npz")
    ids = z["ids"][:, 1:]                       # column 0 is [CLS]; token = vocab ID, CLS/PAD/mask lie above it
    return [r[r < VOCAB_SIZE] for r in ids], z["y"].astype(int)


def token_offset_check(rows, vocab_size=VOCAB_SIZE):
    """Pope's token IDs may be shifted from vocab IDs by special tokens; report the range so a mismatch is visible."""
    allv = np.concatenate(rows)
    return int(allv.min()), int(allv.max()), vocab_size


def read_seqtab(path):
    """Samples x ASV-sequence count table (DADA2 write.table output, tab or space separated)."""
    sep = "\t" if "\t" in open(path).readline() else " "
    t = pd.read_csv(path, sep=sep, index_col=0)
    t.index = t.index.astype(str)
    return t


def read_hits(path):
    """ASV sequence -> vocab ID, using Tataru's best_hits.tsv (query_id, hit_id, query_seq, hit_seq, evalue,
    bitscore, length, pident) with their own filters (e-value < 1e-29, identity >= 99). hit_id 'embedN' = vocab N-1."""
    h = pd.read_csv(path, sep="\t", header=None)
    h.columns = ["query_id", "hit_id", "query_seq", "hit_seq", "evalue", "bitscore", "length", "pident"][:h.shape[1]]
    h = h[(h.evalue < 1e-29) & (h.pident >= 99)]
    vid = h.hit_id.astype(str).str.extract(r"(\d+)$")[0].astype(int) - 1
    return dict(zip(h.query_seq, vid))


def tataru_profiles(seqtab, hits):
    """{sample: vocab ID of each present ASV, by descending ASV count}. ASVs are NOT summed per vocab ID: Pope's
    arrays keep one entry per ASV (Halfvarson has 62,260 repeated IDs, see data/processed/manifest.json), so the
    ranking here mirrors theirs. Unmapped ASVs are dropped."""
    cols = [c for c in seqtab.columns if c in hits]
    vid = np.array([hits[c] for c in cols])
    X = seqtab[cols].to_numpy()
    out = {}
    for s, row in zip(seqtab.index, X):
        nz = np.flatnonzero(row > 0)
        out[s] = vid[nz[np.argsort(-row[nz], kind="stable")]]
    return out


def match(pope, tataru, k=TOP):
    """For each Pope row: (best sample, jaccard, runner-up jaccard) on the top-k taxa sets."""
    names = list(tataru)
    T = [set(tataru[n][:k].tolist()) for n in names]
    res = []
    for r in pope:
        q = set(r[:k].tolist())
        j = np.array([len(q & t) / max(1, len(q | t)) for t in T])
        o = np.argsort(-j)
        res.append((names[o[0]], j[o[0]], j[o[1]] if len(o) > 1 else 0.0))
    return res


def link(cohort, seqtab, mapping, hits, subject_map=None, offset=0):
    pope, y = pope_rows(cohort)
    pope = [r - offset for r in pope]
    st, mp = read_seqtab(seqtab), pd.read_csv(mapping, sep="\t", index_col=0)
    mp.index = mp.index.astype(str)
    prof = tataru_profiles(st.loc[st.index.intersection(mp.index)], read_hits(hits))
    res = match(pope, prof)
    t = pd.DataFrame(res, columns=["sample_id", "match_jaccard", "runner_up_jaccard"])
    t.insert(0, "row", np.arange(len(t)))
    t["label"] = y
    bad = t[(t.match_jaccard < MIN_JACCARD) | (t.match_jaccard - t.runner_up_jaccard < MIN_MARGIN)]
    dup = t[t.sample_id.duplicated(keep=False)]
    diag = next((c for c in DIAG_COLUMNS if c in mp.columns), None)
    if diag:
        t["diagnosis"] = mp.loc[t.sample_id, diag].astype(str).to_numpy()
        wrong = t[t.diagnosis.isin(POS).astype(int) != t.label]
    else:
        wrong = t.iloc[:0]
    print(f"{cohort}: {len(t)} rows; median jaccard {t.match_jaccard.median():.3f}, median margin "
          f"{(t.match_jaccard - t.runner_up_jaccard).median():.3f}; weak {len(bad)}, duplicated {len(dup)}, "
          f"label mismatches {len(wrong)}")
    if len(bad) or len(dup) or len(wrong):
        print(pd.concat([bad, dup, wrong]).drop_duplicates("row").head(20).to_string())
        sys.exit("linking failed: fix the inputs or --offset before using these IDs")
    if subject_map:
        sm = pd.read_csv(subject_map, dtype=str).set_index("sample_id")["subject_id"]
        t["subject_id"] = sm.reindex(t.sample_id).to_numpy()
    else:
        col = next((c for c in SUBJECT_COLUMNS if c in mp.columns), None)
        if col is None:
            sys.exit(f"no subject column in {mapping}; columns are {list(mp.columns)}. Pass --subject-map.")
        t["subject_id"] = mp.loc[t.sample_id, col].astype(str).to_numpy()
    if t.subject_id.isna().any():
        sys.exit(f"{int(t.subject_id.isna().sum())} rows have no subject ID")
    mixed = t.groupby("subject_id").label.nunique()
    if (mixed > 1).any():
        print(f"warning: {int((mixed > 1).sum())} subjects carry both labels")
    SUBJECTS.mkdir(parents=True, exist_ok=True)
    cols = ["row", "sample_id", "subject_id", "label", "match_jaccard", "runner_up_jaccard"]
    t[cols].round(4).to_csv(SUBJECTS / f"{cohort}_subjects.csv", index=False)
    print(f"wrote {SUBJECTS / f'{cohort}_subjects.csv'}: {t.subject_id.nunique()} subjects")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort", choices=["hmp2", "hv"])
    ap.add_argument("--seqtab", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--hits", required=True)
    ap.add_argument("--subject-map")
    ap.add_argument("--offset", type=int, default=0, help="subtract from Pope's token IDs to get vocab IDs")
    a = ap.parse_args()
    lo, hi, v = token_offset_check(pope_rows(a.cohort)[0])
    print(f"Pope token IDs span {lo}..{hi} (vocab size {v})")
    link(a.cohort, a.seqtab, a.mapping, a.hits, a.subject_map, a.offset)
