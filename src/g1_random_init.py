"""Gate 1: is the layer-wise rise of confounder decodability architecture or pretraining? (prereg/gates_v1.md)

  C1 trained   pre120 (hash-verified in G0) + GloVe
  C2 random    ElectraModel(config of pre120), HF _init_weights after torch.manual_seed(s) + GloVe          s = 0..4
  C3           the same random encoder as C2 (same s) + GloVe rows permuted among taxa (rng 1000 + s)
  C4           the same random encoder as C2 (same s) + i.i.d. Gaussian table, sigma = std of GloVe (rng 2000 + s)
  C5           no encoder: mean GloVe vector over the sample's taxa

Steps:
  python src/g1_random_init.py --features   hidden states 0..5 (CLS, mean) of every condition -> data/gates/g1/
  python src/g1_random_init.py --probe      ridge probes + IBD baseline -> results/gates/g1_*.csv, g1_summary.md
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import ElectraConfig, ElectraModel

import pope_model as pm
from e5_probe import cohort_rows
from gate_common import BIG, GIANT, NAMES, RESULTS, ROOT, agp_split, evaluate, load_patients, md_table, risk_meta
from tokens import PAD

OUT = BIG / "g1"
SEEDS = range(5)
CONDITIONS = ["C1"] + [f"{c}_s{s}" for c in ("C2", "C3", "C4") for s in SEEDS]
COHORTS = ("agp_ibd", "hmp2", "hv", "risk")
ALPHAS = np.logspace(-2, 5, 15)
TARGETS = ("log_ntaxa", "log_depth", "log_depth_resid")


def glove():
    return np.load(pm.path("vocab_embeddings"))


def table_from(v):
    """Pope's 26,729-row lookup: taxa rows, mask = column-wise min, CLS = zeros, padding = zeros (pm.input_table)."""
    return torch.tensor(np.vstack([v, v.min(0), np.zeros(v.shape[1]), np.zeros(v.shape[1])]), dtype=torch.float32)


def condition(name):
    """(body, lookup table) of one condition."""
    v = glove()
    if name == "C1":
        return pm.load_encoder(), table_from(v)
    cond, s = name.split("_s")
    s = int(s)
    cfg = ElectraConfig.from_pretrained(pm.path("pretrained_dir") / pm.CFG["e4"]["encoder_checkpoint"])
    torch.manual_seed(s)
    body = ElectraModel(cfg).eval()
    if cond == "C3":
        v = v[np.random.default_rng(1000 + s).permutation(len(v))]
    elif cond == "C4":
        v = np.random.default_rng(2000 + s).normal(0, v.std(), v.shape)
    return body, table_from(v)


def cohort_ids():
    out = {c: pm.pope_order(pm.load_cohort(c)[0])[0] for c in ("agp_ibd", "hmp2", "hv")}
    out["risk"] = pm.pope_order(np.load(ROOT / "data" / "processed" / "risk_512.npy"))[0]
    return out


def features():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    ids = cohort_ids()
    v = glove()
    for c, x in ids.items():          # C5: mean GloVe over the taxa present
        p = OUT / f"C5_{c}.npz"
        if not p.exists():
            out = []
            for s in range(0, len(x), 500):
                xs = x[s:s + 500, 1:]
                m = xs != PAD
                emb = v[np.where(m, xs, 0)]
                out.append((emb * m[..., None]).sum(1) / m.sum(1, keepdims=True))
            np.savez_compressed(p, mean=np.concatenate(out).astype(np.float32))
    for name in CONDITIONS:
        if all((OUT / f"{name}_{c}.npz").exists() for c in COHORTS):
            continue
        t0 = time.time()
        body, table = condition(name)
        if name == "C2_s0":   # the random init really is HF's init
            ln = body.encoder.layer[0].output.LayerNorm.weight
            q = body.encoder.layer[0].attention.self.query.weight
            print(f"  C2_s0 init check: LN weight all 1: {bool((ln == 1).all())}, query std {q.std():.4f}", flush=True)
        for c, x in ids.items():
            cls, mean = pm.all_layer_features(body, x, table)
            np.savez_compressed(OUT / f"{name}_{c}.npz", cls=cls.astype(np.float16), mean=mean.astype(np.float16))
        print(f"{name:7s} {time.time() - t0:5.0f}s", flush=True)


def load(name, cohort, pooling, layer):
    z = np.load(OUT / f"{name}_{cohort}.npz")
    if name == "C5":
        return z["mean"]
    return z[pooling][:, layer].astype(np.float32)


# --- probes ----------------------------------------------------------------------------------------------------

def probe_data(agp_only=False):
    """Rows (E5's cohort-probe rows), targets and patient groups, in e5_meta.csv order."""
    meta = pd.read_csv(ROOT / "results" / "e5_meta.csv")
    rows = cohort_rows(meta)
    if agp_only:
        rows = rows[meta.cohort.to_numpy()[rows] == "agp_ibd"]
    pid = np.concatenate([load_patients(c).patient_id.astype(str).to_numpy() for c in ("agp_ibd", "hmp2", "hv")])
    T = pd.DataFrame(dict(log_ntaxa=np.log(meta.n_taxa), log_depth=np.log(meta.depth)))
    return rows, T.iloc[rows].reset_index(drop=True), pid[rows], meta.cohort.to_numpy()[rows], meta["index"].to_numpy()[rows]


def stacked(name, pooling, layer, cohorts, idx):
    """Feature rows for the probe set: cohorts[i], idx[i] = cohort and row in that cohort's cache."""
    X = {c: load(name, c, pooling, layer) for c in ("agp_ibd", "hmp2", "hv")}
    return np.stack([X[c][i] for c, i in zip(cohorts, idx)])


def ridge_r2(X, y, groups, resid_on=None):
    """Mean outer-fold R2: GroupKFold(5) outside, alpha by GroupKFold(3) inside; optional OLS residualisation of y
    on `resid_on`, fitted on the outer training rows only."""
    scores = []
    for tr, te in GroupKFold(5).split(X, y, groups):
        ytr, yte = y[tr], y[te]
        if resid_on is not None:
            ols = LinearRegression().fit(resid_on[tr, None], ytr)
            ytr, yte = ytr - ols.predict(resid_on[tr, None]), yte - ols.predict(resid_on[te, None])
        gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS}, scoring="r2",
                          cv=GroupKFold(3).split(X[tr], ytr, groups[tr]))
        gs.fit(X[tr], ytr)
        scores.append(r2_score(yte, gs.predict(X[te])))
    return float(np.mean(scores))


def probe_cell(name, pooling, layer, agp_only):
    rows, T, pid, cohorts, idx = probe_data(agp_only)
    X = stacked(name, pooling, layer, cohorts, idx)
    out = []
    for t in TARGETS:
        if t == "log_depth_resid":
            r2 = ridge_r2(X, T.log_depth.to_numpy(), pid, resid_on=T.log_ntaxa.to_numpy())
        else:
            r2 = ridge_r2(X, T[t].to_numpy(), pid)
        out.append(dict(condition=name.split("_s")[0], seed=name.split("_s")[1] if "_s" in name else "",
                        model=name, pooling=pooling, layer=layer, target=t, r2=r2,
                        rows="AGP only" if agp_only else "pooled (E5 rows)", n=len(rows)))
    return out


# --- IBD baseline ----------------------------------------------------------------------------------------------

def baseline_cell(name, pooling):
    tr, hold = agp_split()
    y_agp = load_patients("agp_ibd").label.to_numpy()
    X_agp = load(name, "agp_ibd", pooling, 5)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    clf.fit(X_agp[tr], y_agp[tr])
    risk_rows = np.flatnonzero(risk_meta().set_ileum.to_numpy() == 1)
    giant = load_patients("agp_ibd").patient_id.to_numpy() == GIANT
    sets = {"agp_holdout": ("agp_ibd", hold), "agp_holdout_ex": ("agp_ibd", hold[~giant[hold]]), "hmp2": ("hmp2", np.arange(197)), "hv": ("hv", np.arange(564)),
            "risk_ileum": ("risk", risk_rows)}
    out = []
    for key, (c, r) in sets.items():
        t = load_patients(c)
        p = clf.predict_proba(load(name, c, pooling, 5)[r])[:, 1]
        e = evaluate(p, t.label.to_numpy()[r], t.patient_id.astype(str).to_numpy()[r])
        out.append(dict(condition=name.split("_s")[0], model=name, pooling=pooling, test_set=NAMES[key], **e))
    return out


# --- verdicts --------------------------------------------------------------------------------------------------

def verdicts(P):
    """Per target: ratio of median R2(C2) to R2(C1) at CLS layer 5, the layer 0->5 rise (mean pooling) per seed."""
    P = P[P.rows == "pooled (E5 rows)"]
    rows = []
    for t in TARGETS:
        q = P[P.target == t]
        c1 = q[(q.condition == "C1") & (q.pooling == "cls") & (q.layer == 5)].r2.iloc[0]
        c2 = q[(q.condition == "C2") & (q.pooling == "cls") & (q.layer == 5)].r2
        c2med = float(np.median(c2))
        rise = {}
        for s in map(str, SEEDS):
            m = q[(q.condition == "C2") & (q.seed == s) & (q.pooling == "mean")].set_index("layer").r2
            c = q[(q.condition == "C2") & (q.seed == s) & (q.pooling == "cls")].set_index("layer").r2
            rise[s] = (m[5] > m[0], c[5] > c[1])
        n_rise, n_rise_cls = sum(v[0] for v in rise.values()), sum(v[1] for v in rise.values())
        ratio = c2med / c1 if c1 > 0 else np.nan
        if np.isnan(ratio):
            v = "n/a (R²(C1) ≤ 0)"
        elif ratio >= 0.8 and n_rise >= 4:
            v = "A (architecture)"
        elif ratio <= 0.5:
            v = "B (pretraining)"
        else:
            v = "intermediate"
        rows.append(dict(target=t, r2_C1=c1, r2_C2_median=c2med, r2_C2_min=float(c2.min()), r2_C2_max=float(c2.max()),
                         ratio=ratio, seeds_rising_mean_L0_L5=n_rise, seeds_rising_cls_L1_L5=n_rise_cls, verdict=v))
    return pd.DataFrame(rows)


def probe(jobs):
    names = CONDITIONS + ["C5"]
    grid = [(n, p, l, a) for n in CONDITIONS for p in ("cls", "mean") for l in range(6) for a in (False, True)]
    grid += [("C5", "mean", 0, a) for a in (False, True)]
    t0 = time.time()
    res = Parallel(n_jobs=jobs, verbose=2)(delayed(probe_cell)(*g) for g in grid)
    P = pd.DataFrame([r for rr in res for r in rr])
    P.to_csv(RESULTS / "g1_probes.csv", index=False)
    print(f"probes done {time.time() - t0:.0f}s", flush=True)
    res = Parallel(n_jobs=jobs, verbose=2)(delayed(baseline_cell)(n, p) for n in names for p in
                                           (("mean",) if n == "C5" else ("cls", "mean")))
    B = pd.DataFrame([r for rr in res for r in rr])
    B.to_csv(RESULTS / "g1_ibd_baseline.csv", index=False)
    V = verdicts(P)
    V.to_csv(RESULTS / "g1_verdicts.csv", index=False)
    summary(P, B, V)


def summary(P, B, V):
    prim = V[V.target.isin(["log_ntaxa", "log_depth"])].verdict
    overall = prim.iloc[0] if prim.nunique() == 1 else "mixed: " + " / ".join(prim)
    q = B[(B.pooling == "cls") | (B.condition == "C5")]
    agp = q[q.test_set == NAMES["agp_holdout"]].groupby("condition").auroc_sample.median()
    glove_gap = agp["C3"] - agp["C2"]
    L = ["# Gate 1: genuine random initialisation\n",
         "Pre-registration: `prereg/gates_v1.md`. Script: `src/g1_random_init.py`. Probe rows: E5's 2,761 pooled rows "
         "(2,000 AGP-IBD + HMP2 + Halfvarson); outer GroupKFold(5) by patient, α by inner GroupKFold(3).\n",
         f"**G1 verdict: {overall}.**\n", "## Verdict per target (CLS, layer 5; C2 = median of 5 seeds)\n",
         md_table(V), "\nRise test: mean pooling layer 0 → 5 (pre-registered; layer-0 CLS is constant). "
         "CLS layer 1 → 5 shown for reference.\n", "## R² by layer (pooled rows, median over seeds for C2–C4)\n"]
    Pp = P[P.rows == "pooled (E5 rows)"]
    for t in TARGETS:
        for pool in ("cls", "mean"):
            g = Pp[(Pp.target == t) & ((Pp.pooling == pool) | (Pp.condition == "C5"))]
            tab = g.groupby(["condition", "layer"]).r2.median().unstack("layer")
            tab.columns = [f"L{c}" for c in tab.columns]
            L += [f"\n**{t}, {pool}**\n", md_table(tab.reset_index())]
    L += ["\n## Random-feature IBD baseline (LR C=0.1 on layer 5; median over seeds)\n"]
    tab = B.groupby(["condition", "pooling", "test_set"])[["auroc_sample", "auroc_patient"]].median().reset_index()
    L += [md_table(tab), f"\nSecondary GloVe criterion (AGP hold-out, CLS L5, sample level): median C3 − median C2 = "
          f"{glove_gap:+.3f} → {'|gap| ≤ 0.02: GloVe semantics do not help a random model' if abs(glove_gap) <= 0.02 else '|gap| > 0.02: the table matters to a random model'}.\n"]
    (RESULTS / "g1_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:6]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.features:
        features()
    if a.probe:
        probe(a.jobs)
