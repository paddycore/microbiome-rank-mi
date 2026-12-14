"""Shared pieces of the gate checks (prereg/gates_v1.md): paths, patient tables, the AGP split, evaluate().

evaluate(scores, labels, patient_ids) is the one function every gate uses to score P(IBD):
  sample-level AUROC, patient-level AUROC (a patient's score = mean of its samples' scores), and a 95% percentile CI
  for each from a cluster bootstrap that resamples PATIENTS with replacement (all of a drawn patient's samples kept).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "gates"
BIG = ROOT / "data" / "gates"                   # git-ignored: features, head weights
PATIENTS = ROOT / "data" / "subjects" / "gates"
COHORTS = ("agp_ibd", "hmp2", "hv", "risk")
NAMES = {"agp_ibd": "AGP-IBD", "hmp2": "HMP2", "hv": "Halfvarson", "risk": "RISK", "agp_holdout": "AGP-IBD hold-out",
         "risk_ileum": "RISK ileum", "agp_holdout_ex": "AGP-IBD hold-out excl. giant cluster (post hoc)"}
GIANT = "agp_0:1702"   # the 519-sample inferred control "patient" that landed in the hold-out (see summary: deviations)
N_BOOT, BOOT_SEED = 2000, 0
for d in (RESULTS, BIG):
    d.mkdir(parents=True, exist_ok=True)


# --- AUROC -----------------------------------------------------------------------------------------------------

def auroc(y, s):
    """Mann-Whitney AUROC with average ranks for ties (equals sklearn's roc_auc_score). y in {0, 1}."""
    y = np.asarray(y).astype(bool)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def patient_table(scores, labels, patient_ids):
    """(patient scores, patient labels, patient codes per sample). Raises if a patient has two labels."""
    codes, uniq = pd.factorize(pd.Series(np.asarray(patient_ids)).astype(str))
    G = len(uniq)
    cnt = np.bincount(codes, minlength=G)
    s = np.bincount(codes, weights=np.asarray(scores, float), minlength=G) / cnt
    lab_sum = np.bincount(codes, weights=np.asarray(labels, float), minlength=G)
    if not np.all((lab_sum == 0) | (lab_sum == cnt)):
        bad = uniq[(lab_sum != 0) & (lab_sum != cnt)][:5].tolist()
        raise ValueError(f"patients with mixed labels: {bad}")
    return s, (lab_sum > 0).astype(int), codes


def members(codes):
    """List of sample-index arrays, one per patient code 0..G-1."""
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.cumsum(np.bincount(codes))[:-1])


def patient_resamples(G, n_boot=N_BOOT, seed=BOOT_SEED):
    """(n_boot, G) array of patient indices drawn with replacement. Shared across every quantity of one analysis."""
    return np.random.default_rng(seed).integers(0, G, (n_boot, G))


def evaluate(scores, labels, patient_ids, n_boot=N_BOOT, seed=BOOT_SEED):
    """Sample- and patient-level AUROC with patient-cluster-bootstrap 95% percentile CIs (resamples with one class
    skipped). patient_ids=None means every sample is its own patient."""
    scores, labels = np.asarray(scores, float), np.asarray(labels).astype(int)
    if patient_ids is None:
        patient_ids = np.arange(len(scores))
    ps, py, codes = patient_table(scores, labels, patient_ids)
    mem = members(codes)
    sample_b, patient_b = [], []
    for pick in patient_resamples(len(ps), n_boot, seed):
        yb = py[pick]
        if yb.min() == yb.max():
            continue
        patient_b.append(auroc(yb, ps[pick]))
        idx = np.concatenate([mem[g] for g in pick])
        sample_b.append(auroc(labels[idx], scores[idx]))
    slo, shi = np.percentile(sample_b, [2.5, 97.5])
    plo, phi = np.percentile(patient_b, [2.5, 97.5])
    return dict(auroc_sample=auroc(labels, scores), sample_lo=slo, sample_hi=shi,
                auroc_patient=auroc(py, ps), patient_lo=plo, patient_hi=phi,
                n_samples=len(scores), n_patients=len(ps), n_pos_patients=int(py.sum()),
                n_neg_patients=int(len(py) - py.sum()), n_boot_used=len(patient_b))


# --- patient tables and splits ---------------------------------------------------------------------------------

def load_patients(cohort, level=None):
    """DataFrame row, patient_id, id_source, label for `cohort`. level: HMP2 sensitivity ('coarse70' or 'sample')."""
    if cohort == "hmp2" and level == "sample":
        t = pd.read_csv(PATIENTS / "hmp2_patients.csv")
        return t.assign(patient_id=t.row.astype(str), id_source="none (sample level)")
    if cohort == "hmp2" and level == "coarse70":
        t = pd.read_csv(ROOT / "data" / "subjects" / "inferred" / "hmp2_subjects_coarse70.csv")
        return pd.DataFrame(dict(row=t.row, patient_id=t.subject_id, id_source="inferred (coarse70)", label=t.label))
    t = pd.read_csv(PATIENTS / f"{cohort}_patients.csv")
    assert (t.row.to_numpy() == np.arange(len(t))).all()
    return t


def agp_split():
    """(train rows, hold-out rows) of AGP-IBD: StratifiedGroupKFold(5, shuffle, 0) by inferred patient, fold 0 held out."""
    t = load_patients("agp_ibd")
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    train, hold = next(sgk.split(np.zeros(len(t)), t.label.to_numpy(), t.patient_id.astype(str).to_numpy()))
    return np.sort(train), np.sort(hold)


def risk_meta():
    """results/e11_meta.csv: one row per RISK sample in risk_512.npy order (subject, y, set flags)."""
    return pd.read_csv(ROOT / "results" / "e11_meta.csv")


def eval_sets():
    """{set name: (cohort, row indices into that cohort's cache)} for every set scored by G1-G3."""
    _, hold = agp_split()
    m = risk_meta()
    return {"agp_holdout": ("agp_ibd", hold), "hmp2": ("hmp2", np.arange(197)), "hv": ("hv", np.arange(564)),
            "risk_ileum": ("risk", np.flatnonzero(m.set_ileum.to_numpy() == 1))}


def set_labels_and_patients(name, level=None):
    """(labels, patient ids) of one eval set, in the row order of eval_sets()[name]."""
    cohort, rows = eval_sets()[name]
    t = load_patients(cohort, level if cohort == "hmp2" else None)
    return t.label.to_numpy()[rows].astype(int), t.patient_id.astype(str).to_numpy()[rows]


def md_table(df, floatfmt="{:.3f}"):
    """Markdown table without the optional `tabulate` dependency."""
    f = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
