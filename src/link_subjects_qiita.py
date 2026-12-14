"""Link each row of Pope et al.'s Halfvarson array to a Qiita study 1629 sample and patient, without Tataru's tables.

Why this script exists: src/link_subjects.py needs Tataru & David's halfvarson/seqtab.txt, mapping.txt and
embed_2/best_hits.tsv, but files.cgrb.oregonstate.edu/David_Lab/microbiome_embeddings/data/ answered 403 for every
file on 2026-12-08. Tataru's halfvarson/mapping.txt is Qiita study 1629's sample information (their code reads its
columns sample_name, diagnosis_full and patientnumber), so the public Qiita artifacts give the same samples and the
same patient numbers:

  sample information  https://qiita.ucsd.edu/public_download/?data=sample_information&study_id=1629
                      -> 1629_20230206-074214.txt   sha256 4cd6d2a4b32053d03f6d7ba9d331394f6e2739dbd13a23bebf48588b3eb800c2
  Deblur 2021.09      https://qiita.ucsd.edu/public_artifact_download/?artifact_id=131240  (all.biom, 90-nt reads)
                      -> all.biom                   sha256 f355d1f3cfeda1ef9904687536467ca2690073a195ba870b3eabfd5662fb7e84
kept in data/external/qiita_1629/ (not in git).

Matching is by content:
  1. Qiita's deblur ASVs are 90 nt and start one base into the vocabulary's 141-nt sequences, i.e. at vocab[1:91].
     90 nt cannot tell some vocab IDs apart, so both sides are projected onto the distinct 90-nt windows of the
     vocabulary: Pope's read counts (data/processed/hv_X.npy, duplicate IDs already summed) are summed per window;
     Qiita ASVs that equal a window are summed per window and the rest are dropped.
  2. Similarity is the Bhattacharyya coefficient (Hellinger affinity) sum(sqrt(p * q)) between relative abundances.
  3. Each Pope row goes to its most similar sample among Qiita's CD/UC/HC samples (Tataru's filter).

The link is accepted only if every row passes all of these, else the script stops and writes nothing:
  - one-to-one: no sample is used twice, and the global optimal assignment (Hungarian) agrees with the per-row best;
  - the sample's diagnosis (CD/UC = 1, HC = 0) equals Pope's label;
  - best affinity >= MIN_AFFINITY;
  - the linked sample names increase strictly with the row index. Pope's rows follow Tataru's mapping order, which is
    Qiita's sample_name order; the content match never looks at order, so a strictly increasing result is an
    independent check. It also settles rows whose best sample and the best sample of ANOTHER patient look alike
    (a few Qiita samples from different patients are near-identical); those rows are counted and printed.

    python src/link_subjects_qiita.py           # writes data/subjects/hv_subjects.csv

Columns: row, sample_id, subject_id (Qiita `patientnumber`), label, diagnosis, match_affinity, runner_up_affinity
(next-best sample, any patient), other_subject_affinity (best sample of a different patient). Public IDs only.
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from _paths import PROCESSED, ROOT
from cluster_boot import SUBJECTS

QIITA = ROOT / "data" / "external" / "qiita_1629"
BIOM, SAMPLE_INFO = QIITA / "all.biom", QIITA / "1629_20230206-074214.txt"
VOCAB_FASTA = ROOT / "data" / "raw" / "seqs_.07_embed.fasta"
VOCAB_SIZE = 26726            # embed26727 is <unk> (data/processed/manifest.json)
WINDOW = (1, 91)              # Qiita's 90-nt reads cover vocab[1:91]
KEEP_DX = ["CD", "UC", "HC"]  # Tataru's filter (predict_halfvarson.py)
POS_DX = {"CD", "UC"}
MIN_AFFINITY = 0.8
CLOSE = 0.05                  # report rows whose best other-patient sample is this close


def read_vocab(path=VOCAB_FASTA, n=VOCAB_SIZE):
    """List of the n vocab sequences, index = vocab ID (FASTA header embed{ID+1})."""
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
        elif name and name.startswith("embed"):
            seqs[int(name[5:]) - 1] = line
            name = None
    return [seqs[i] for i in range(n)]


def windows(vocab, start=WINDOW[0], stop=WINDOW[1]):
    """(window index per vocab ID, {window sequence: index}); windows indexed in sorted order."""
    keys = sorted({s[start:stop] for s in vocab})
    idx = {k: i for i, k in enumerate(keys)}
    return np.array([idx[s[start:stop]] for s in vocab]), idx


def project(X, col_window, n_windows):
    """Sum the columns of X (rows x features) that share a window: rows x n_windows."""
    out = np.zeros((X.shape[0], n_windows))
    np.add.at(out.T, col_window, np.asarray(X, dtype=float).T)
    return out


def read_biom(path=BIOM):
    """(feature IDs, sample IDs, samples x features dense counts) from a BIOM 2.1 (HDF5) table."""
    import h5py
    with h5py.File(path, "r") as f:
        obs = [x.decode() for x in f["observation/ids"][:]]
        sam = [x.decode() for x in f["sample/ids"][:]]
        data, ind, ptr = (f[f"sample/matrix/{k}"][:] for k in ("data", "indices", "indptr"))
    M = np.zeros((len(sam), len(obs)))
    for j in range(len(sam)):
        M[j, ind[ptr[j]:ptr[j + 1]]] = data[ptr[j]:ptr[j + 1]]
    return obs, sam, M


def affinity(A, B):
    """Bhattacharyya coefficient between every row of A and every row of B (both raw counts)."""
    P = np.sqrt(A / A.sum(1, keepdims=True))
    Q = np.sqrt(B / B.sum(1, keepdims=True))
    return P @ Q.T


def link_rows(S, names, subjects):
    """Per-row best sample, next-best sample and best other-subject sample, from the affinity matrix S."""
    o = np.argsort(-S, axis=1, kind="stable")
    best = o[:, 0]
    other = np.array([o[i][subjects[o[i]] != subjects[best[i]]][0] for i in range(len(S))])
    r = np.arange(len(S))
    return pd.DataFrame({"row": r, "sample_id": np.asarray(names)[best], "subject_id": subjects[best],
                         "match_affinity": S[r, best], "runner_up_affinity": S[r, o[:, 1]],
                         "other_subject_affinity": S[r, other], "_best": best, "_other": other})


def check(t, S, names, y, dx):
    """List of failed checks (empty = accept)."""
    fails = []
    if t.sample_id.duplicated().any():
        fails.append(f"{int(t.sample_id.duplicated(keep=False).sum())} rows share a sample")
    _, col = linear_sum_assignment(-S)
    if (col != t._best.to_numpy()).any():
        fails.append(f"Hungarian assignment differs from per-row best on {int((col != t._best).sum())} rows")
    if (dx[t._best] != y).any():
        fails.append(f"{int((dx[t._best] != y).sum())} rows disagree with the sample's diagnosis")
    if (t.match_affinity < MIN_AFFINITY).any():
        fails.append(f"{int((t.match_affinity < MIN_AFFINITY).sum())} rows have affinity < {MIN_AFFINITY}")
    rank = pd.Series(np.arange(len(names)), index=sorted(names)).loc[t.sample_id].to_numpy()
    if (np.diff(rank) <= 0).any():
        fails.append(f"sample order breaks at rows {np.flatnonzero(np.diff(rank) <= 0)[:10].tolist()}")
    return fails


def order_settles(t, names):
    """For each row, True if putting its best other-patient sample in its place would break the name order."""
    srt = {n: i for i, n in enumerate(sorted(names))}
    rank = np.array([srt[s] for s in t.sample_id])
    alt = np.array([srt[names[k]] for k in t._other])
    lo = np.r_[-1, rank[:-1]]
    hi = np.r_[rank[1:], len(names)]
    return ~((alt > lo) & (alt < hi))


def main():
    vocab = read_vocab()
    v2w, widx = windows(vocab)
    nw = len(widx)
    X = np.load(PROCESSED / "hv_X.npy")
    y = np.load(PROCESSED / "hv_y.npy").astype(int)
    A = project(X, v2w, nw)

    obs, sam, M = read_biom()
    info = pd.read_csv(SAMPLE_INFO, sep="\t", dtype=str).set_index("sample_name")
    info = info[info.diagnosis_full.isin(KEEP_DX)]
    names = [s for s in sam if s in info.index]
    M = M[[sam.index(s) for s in names]]
    o2w = np.array([widx.get(s, -1) for s in obs])
    hit = o2w >= 0
    B = project(M[:, hit], o2w[hit], nw)
    mapped = B.sum(1) / np.maximum(M.sum(1), 1)
    ok = B.sum(1) > 0
    print(f"Qiita 1629: {len(sam)} samples, {len(obs)} ASVs; CD/UC/HC with reads {len(names)}; "
          f"{int(hit.sum())} ASVs equal a vocab window; median read fraction mapped {np.median(mapped[ok]):.4f}; "
          f"{int((~ok).sum())} samples with no mapped reads dropped")
    names, B = [n for n, k in zip(names, ok) if k], B[ok]
    subjects = info.loc[names, "patientnumber"].astype(str).to_numpy()
    dx = info.loc[names, "diagnosis_full"].isin(POS_DX).astype(int).to_numpy()

    S = affinity(A, B)
    t = link_rows(S, names, subjects)
    t.insert(3, "label", y)
    t.insert(4, "diagnosis", info.loc[t.sample_id, "diagnosis_full"].to_numpy())
    margin = t.match_affinity - t.other_subject_affinity
    print(f"hv: {len(t)} rows -> {t.sample_id.nunique()} samples, {t.subject_id.nunique()} patients; affinity median "
          f"{t.match_affinity.median():.3f} (min {t.match_affinity.min():.3f}); margin over best other-patient sample "
          f"median {margin.median():.3f} (min {margin.min():.3f})")
    fails = check(t, S, names, y, dx)
    if fails:
        sys.exit("linking failed: " + "; ".join(fails))
    close = t[margin < CLOSE]
    settled = order_settles(t, names)
    print(f"{len(close)} rows have another patient's sample within {CLOSE} affinity; the name order rules that "
          f"sample out for {int(settled[close.index].sum())} of them")
    if len(close):
        show = close.assign(other_sample=np.asarray(names)[close._other], other_subject=subjects[close._other],
                            order_rules_out=settled[close.index])
        print(show[["row", "sample_id", "subject_id", "match_affinity", "other_sample", "other_subject",
                    "other_subject_affinity", "order_rules_out"]].round(3).to_string(index=False))
    mixed = t.groupby("subject_id").label.nunique()
    if (mixed > 1).any():
        print(f"warning: {int((mixed > 1).sum())} patients carry both labels")
    SUBJECTS.mkdir(parents=True, exist_ok=True)
    out = SUBJECTS / "hv_subjects.csv"
    t.drop(columns=["_best", "_other"]).round(4).to_csv(out, index=False)
    per = t.subject_id.value_counts()
    print(f"wrote {out}: {len(t)} rows, {len(per)} patients, {per.mean():.2f} samples per patient (max {per.max()})")
    return t


if __name__ == "__main__":
    main()
