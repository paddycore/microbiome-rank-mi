"""G0 item 3: one patient table per cohort, data/subjects/gates/<cohort>_patients.csv (row, patient_id, id_source, label).

  hv       real: data/subjects/hv_subjects.csv (Qiita 1629 link, src/link_subjects_qiita.py)
  risk     real: host_subject_id from Qiita 1939 sample information, via results/e11_meta.csv (src/e11_risk_data.py)
  hmp2     inferred: data/subjects/inferred/hmp2_subjects_calibrated.csv (src/infer_clusters.py, t = 0.687)
  agp_ibd  inferred here with the same method and threshold: average linkage on 1 - Jaccard of the top-512 taxa
           sets, within each label, cut at t = 0.687 (the Halfvarson-calibrated value in data/subjects/inferred/levels.csv)

Also checks the split rules of prereg/gates_v1.md: labels constant within a patient, and no patient on both sides of
the AGP 80/20 split. Writes results/gates/g0_patients.csv.

    python src/gate_ids.py
"""
import numpy as np
import pandas as pd
from scipy import sparse

import pope_model as pm
from gate_common import PATIENTS, RESULTS, agp_split, load_patients, risk_meta
from infer_clusters import cluster

T_CAL = 0.687


def taxa_matrix(arr):
    """Sparse binary (n, vocab) matrix of the taxa present in each (n, 512, 2) sample."""
    rows, cols = np.nonzero(arr[:, :, 1] > 0)
    ids = arr[rows, cols, 0].astype(int)
    return sparse.csr_matrix((np.ones(len(ids), np.float32), (rows, ids)), shape=(len(arr), 26726))


def jaccard_distance(B):
    inter = (B @ B.T).toarray()
    size = np.asarray(B.sum(1)).ravel()
    union = size[:, None] + size[None, :] - inter
    D = 1 - inter / np.maximum(union, 1)
    np.fill_diagonal(D, 0)
    return D


def agp_clusters():
    arr, y = pm.load_cohort("agp_ibd")
    D = jaccard_distance(taxa_matrix(arr))
    nn = np.where(np.eye(len(D), dtype=bool), np.inf, D).min(1)
    print(f"AGP nearest-neighbour Jaccard similarity: median {1 - np.median(nn):.3f}; "
          f"share with a neighbour closer than t: {(nn < T_CAL).mean():.3f}", flush=True)
    return cluster(D, y, T_CAL), y


def main():
    PATIENTS.mkdir(parents=True, exist_ok=True)
    hv = pd.read_csv(pm.ROOT / "data" / "subjects" / "hv_subjects.csv")
    pd.DataFrame(dict(row=hv.row, patient_id="hv" + hv.subject_id.astype(str), id_source="real (Qiita 1629)",
                      label=hv.label)).to_csv(PATIENTS / "hv_patients.csv", index=False)
    m = risk_meta()
    pd.DataFrame(dict(row=m["index"], patient_id=m.subject, id_source="real (Qiita 1939 host_subject_id)", label=m.y)) \
        .to_csv(PATIENTS / "risk_patients.csv", index=False)
    h = pd.read_csv(pm.ROOT / "data" / "subjects" / "inferred" / "hmp2_subjects_calibrated.csv")
    pd.DataFrame(dict(row=h.row, patient_id="hmp2_" + h.subject_id.astype(str), id_source="inferred (calibrated t=0.687)",
                      label=h.label)).to_csv(PATIENTS / "hmp2_patients.csv", index=False)
    g, y = agp_clusters()
    pd.DataFrame(dict(row=np.arange(len(y)), patient_id=["agp_" + s for s in g], id_source="inferred (t=0.687)",
                      label=y)).to_csv(PATIENTS / "agp_ibd_patients.csv", index=False)

    rows = []
    for c in ("agp_ibd", "hmp2", "hv", "risk"):
        t = load_patients(c)
        sizes = t.patient_id.value_counts()
        const = bool((t.groupby("patient_id").label.nunique() == 1).all())
        rows.append(dict(cohort=c, id_source=t.id_source.iloc[0], samples=len(t), patients=len(sizes),
                         max_samples_per_patient=int(sizes.max()), mean_samples_per_patient=round(sizes.mean(), 2),
                         labels_constant_within_patient=const))
    tr, ho = agp_split()
    t = load_patients("agp_ibd")
    leak = set(t.patient_id[tr]) & set(t.patient_id[ho])
    yy = t.label.to_numpy()
    rows.append(dict(cohort="agp_ibd split 80/20", id_source="inferred", samples=f"{len(tr)} / {len(ho)}",
                     patients=f"{t.patient_id[tr].nunique()} / {t.patient_id[ho].nunique()}",
                     max_samples_per_patient=f"IBD {int(yy[tr].sum())} / {int(yy[ho].sum())}",
                     mean_samples_per_patient="", labels_constant_within_patient=f"patients on both sides: {len(leak)}"))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "g0_patients.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
