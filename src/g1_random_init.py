"""Gate 1: is the layer-wise growth of confounder signal architectural, or learned in pretraining? (prereg/gates_v1.md)

The earlier "untrained" control (pre0) is the epoch-105 checkpoint (G0 item 1), so this gate builds TRUE random
encoders and re-runs the confounder probes.

Conditions (encoder x taxa table):
  C1 trained          pre120 (hash-checked in G0), real GloVe; states from the E5/E11 cache          1 seed
  C2 random           ElectraModel(config of pre120) with its own _init_weights, real GloVe          5 seeds
  C3 random+shuffle   the SAME random encoder as C2 for that seed, GloVe rows permuted across taxa   5 seeds
  C4 random+Gaussian  the SAME random encoder, isotropic Gaussian rows with GloVe's mean squared norm 5 seeds
  C5 no encoder       the mean of the sample's GloVe vectors (no projection, no position)            1
Random encoders re-draw everything before the encoder too: position and token-type embeddings, embedding
LayerNorm, embeddings_project. The mask row of each taxa table is its column-wise minimum, as in Pope's dataset.py.

Probes (ridge, standardised features, alpha by nested GroupKFold):
  targets   log n_taxa (taxa the model sees, max 512), log read depth (E5's definition: total reads of the full
            count matrix), and log depth residualised on log n_taxa (OLS with intercept on the probe rows)
  rows      E5's probe rows (2,000 AGP-IBD rows drawn with seed 0, all HMP2, all Halfvarson), so the numbers are
            comparable with the claim under test; GroupKFold(5) by subject (AGP and HMP2 inferred, Halfvarson real)
  features  [CLS] and mean pooling, hidden states 0..5. Layer-0 [CLS] is the same for every sample by construction.
  score     pooled out-of-fold R^2
IBD baseline: logistic regression (standardised, class-balanced, C by inner grouped CV) on layer-5 [CLS]:
  in-domain = out-of-fold scores over AGP-IBD (StratifiedGroupKFold(5) by subject), cross-study = fit on all of
  AGP-IBD, scored on HMP2, Halfvarson and the RISK sets; all patient-level via gate_eval.evaluate.

    python src/g1_random_init.py --extract     # forward passes, about 2 min per encoder on a laptop CPU
    python src/g1_random_init.py --probe       # ridge probes + IBD baseline -> results/gates/g1_*.csv
    python src/g1_random_init.py --report      # verdicts -> results/gates/g1_summary.json
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import ElectraConfig, ElectraModel

import gates_common as gc
import pope_model as pm
from gate_eval import auroc, evaluate
from tokens import PAD

G1 = gc.G["g1"]
SEEDS = G1["seeds"]
ALPHAS = np.logspace(*G1["probe_alphas_log10"])
RANDOM_CONDS = ("C2", "C3", "C4")
TARGETS = ("log_ntaxa", "log_depth", "log_depth_resid")
PRIMARY_TARGETS = ("log_ntaxa", "log_depth")
POOLINGS = ("cls", "mean")
LAST = 5


# --- encoders and taxa tables ---------------------------------------------------------------------------------

def glove():
    return np.load(pm.path("vocab_embeddings")).astype(np.float32)


def table_from(v):
    """Pope's 26,729-row lookup table around taxa rows v: + mask (column min) + CLS (zeros) + padding (zeros)."""
    return torch.tensor(np.vstack([v, v.min(0), np.zeros(v.shape[1]), np.zeros(v.shape[1])]), dtype=torch.float32)


def taxa_rows(cond, seed):
    v = glove()
    if cond == "C3":
        return v[np.random.default_rng(10_000 + seed).permutation(len(v))]
    if cond == "C4":
        sigma = np.sqrt((v.astype(np.float64) ** 2).sum(1).mean() / v.shape[1])
        return np.random.default_rng(20_000 + seed).normal(0.0, sigma, v.shape).astype(np.float32)
    return v


def random_encoder(seed):
    """A fresh ElectraModel with pre120's config; every weight comes from the model's own _init_weights."""
    cfg = ElectraConfig.from_pretrained(pm.path("pretrained_dir") / pm.CFG["e4"]["encoder_checkpoint"])
    torch.manual_seed(seed)
    return ElectraModel(cfg).eval().to(pm.device())


def encoder_stats(enc):
    sd = enc.state_dict()
    w = [t.float() for k, t in sd.items() if ".encoder.layer." in f".{k}" and k.endswith("weight") and t.dim() == 2]
    return {"block_weight_std": float(torch.cat([x.reshape(-1) for x in w]).std()),
            "position_std": float(sd["embeddings.position_embeddings.weight"].float().std())}


def state_file(cond, seed, cohort):
    return gc.heavy_path(f"g1_{cond}_s{seed}_{cohort}.npz")


def token_ids(cohort):
    arr = np.load(gc.PROCESSED / gc.G["risk_samples"]) if cohort == "risk" else pm.load_cohort(cohort)[0]
    return pm.pope_order(arr)[0]


def glove_mean(ids, v):
    """C5: mean GloVe vector over the taxa of each sample (no [CLS], no padding)."""
    out = np.zeros((len(ids), v.shape[1]), dtype=np.float32)
    for i, row in enumerate(ids):
        t = row[1:][row[1:] != PAD]
        out[i] = v[t].mean(0)
    return out


def extract():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    ids = {c: token_ids(c) for c in gc.COHORTS}
    log = []
    for seed in SEEDS:
        enc = random_encoder(seed)
        stats = encoder_stats(enc)
        for cond in RANDOM_CONDS:
            table = table_from(taxa_rows(cond, seed))
            for c in gc.COHORTS:
                path = state_file(cond, seed, c)
                if path.exists():
                    continue
                t0 = time.time()
                cls, mean = pm.all_layer_features(enc, ids[c], table)
                np.savez_compressed(path, cls=cls.astype(np.float16), mean=mean.astype(np.float16))
                print(f"{cond} seed {seed} {c:8s} n={len(cls):5d} {time.time() - t0:5.0f}s", flush=True)
            log.append({"cond": cond, "seed": seed, **stats})
    v = glove()
    for c in gc.COHORTS:
        path = state_file("C5", 0, c)
        if not path.exists():
            g = glove_mean(ids[c], v)[:, None, :]
            np.savez_compressed(path, cls=g.astype(np.float16), mean=g.astype(np.float16))
    pd.DataFrame(log).to_csv(gc.out_path("g1_encoders.csv"), index=False)


def states(cond, seed, cohort):
    """(cls, mean) float32, (n, L, d): L = 6 hidden states, or 1 for C5."""
    if cond == "C1":
        return gc.cached_states(gc.PRETRAINED, cohort)
    z = np.load(state_file(cond, seed, cohort))
    return z["cls"].astype(np.float32), z["mean"].astype(np.float32)


def encoders():
    return [("C1", 0)] + [(c, s) for c in RANDOM_CONDS for s in SEEDS] + [("C5", 0)]


# --- probes ---------------------------------------------------------------------------------------------------

def probe_rows():
    """E5's probe rows as (cohort, row) pairs, plus targets and subject groups."""
    meta = pd.read_csv(gc.ROOT / "results" / "e5_meta.csv")
    rng = np.random.default_rng(pm.CFG["e5"]["seed"])
    agp = np.flatnonzero(meta.cohort == "agp_ibd")
    keep = np.sort(rng.choice(agp, size=min(pm.CFG["e5"]["agp_subsample"], len(agp)), replace=False))
    rows = np.concatenate([keep, np.flatnonzero(meta.cohort != "agp_ibd")])
    m = meta.iloc[rows].reset_index(drop=True)
    groups = np.array([f"{c}:{gc.subjects(c)[i]}" for c, i in zip(m.cohort, m["index"])])
    ln, ld = np.log(m.n_taxa.to_numpy(float)), np.log(m.depth.to_numpy(float))
    A = np.c_[np.ones(len(ln)), ln]
    resid = ld - A @ np.linalg.lstsq(A, ld, rcond=None)[0]
    return m, {"log_ntaxa": ln, "log_depth": ld, "log_depth_resid": resid}, groups


def probe_matrix(cond, seed, pooling, layer, m):
    parts = []
    for c in ("agp_ibd", "hmp2", "hv"):
        idx = m["index"][m.cohort == c].to_numpy()
        parts.append(states(cond, seed, c)[0 if pooling == "cls" else 1][idx, layer])
    return np.concatenate(parts)


def ridge_predictions(Xtr, ytr, Xte, alphas=ALPHAS):
    """(n_alphas, n_test) ridge predictions on standardised features (constant columns become 0), via one SVD."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    const = sd < 1e-8
    sd[const] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    A[:, const] = 0.0
    B[:, const] = 0.0
    ym = ytr.mean()
    U, s, Vt = np.linalg.svd(A.astype(np.float64), full_matrices=False)
    uty = U.T @ (ytr - ym)
    coefs = Vt.T @ ((s / (s ** 2 + alphas[:, None])) * uty).T        # (d, n_alphas)
    return (B.astype(np.float64) @ coefs).T + ym


def nested_r2(X, y, groups, n_folds=G1["n_folds"]):
    """Pooled out-of-fold R^2 with alpha picked by an inner GroupKFold on each outer training set."""
    pred = np.empty(len(y))
    chosen = []
    for tr, te in GroupKFold(n_folds).split(X, y, groups):
        sse = np.zeros(len(ALPHAS))
        for itr, ite in GroupKFold(n_folds).split(X[tr], y[tr], groups[tr]):
            p = ridge_predictions(X[tr][itr], y[tr][itr], X[tr][ite])
            sse += ((p - y[tr][ite]) ** 2).sum(1)
        a = ALPHAS[int(np.argmin(sse))]
        chosen.append(a)
        pred[te] = ridge_predictions(X[tr], y[tr], X[te], np.array([a]))[0]
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(), chosen


def probe_cell(cond, seed, m, targets, groups):
    out = []
    n_layers = 1 if cond == "C5" else 6
    for pooling in POOLINGS:
        for layer in range(n_layers):
            X = probe_matrix(cond, seed, pooling, layer, m)
            for t in TARGETS:
                r2, alphas = nested_r2(X, targets[t], groups)
                out.append({"cond": cond, "seed": seed, "pooling": pooling, "layer": layer, "target": t,
                            "r2": r2, "alpha_median": float(np.median(alphas))})
    if cond == "C1":   # rule 2 of the pre-registration: permuted targets must give R^2 <= ~0
        X = probe_matrix(cond, seed, "cls", LAST, m)
        rng = np.random.default_rng(0)
        for t in TARGETS:
            r2, _ = nested_r2(X, rng.permutation(targets[t]), groups)
            out.append({"cond": "C1_permuted_target", "seed": 0, "pooling": "cls", "layer": LAST, "target": t, "r2": r2})
    return out


# --- IBD baseline ---------------------------------------------------------------------------------------------

def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def pick_C(X, y, g):
    folds = list(StratifiedGroupKFold(G1["n_folds"], shuffle=True, random_state=1).split(X, y, g))
    best, best_auc = None, -1
    for C in G1["lr_C"]:
        p = np.empty(len(y))
        for tr, te in folds:
            p[te] = lr(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        a = auroc(y, p)
        if a > best_auc:
            best, best_auc = C, a
    return best


def ibd_cell(cond, seed):
    torch.set_num_threads(1)
    layer = 0 if cond == "C5" else LAST
    X = states(cond, seed, "agp_ibd")[0][:, layer]
    y, g = gc.labels("agp_ibd"), gc.subjects("agp_ibd")
    oof = np.empty(len(y))
    for tr, te in StratifiedGroupKFold(G1["n_folds"], shuffle=True, random_state=0).split(X, y, g):
        C = pick_C(X[tr], y[tr], g[tr])
        oof[te] = lr(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    rows = [{"cond": cond, "seed": seed, "set": "agp_cv", **evaluate(oof, y, g, gc.G["n_boot"], gc.G["boot_seed"])}]
    C = pick_C(X, y, g)
    clf = lr(C).fit(X, y)
    for name in gc.EVAL_SETS:
        if name == "agp_holdout":
            continue
        cohort, idx = gc.set_rows(name)
        Xs = states(cond, seed, cohort)[0][idx, layer]
        ys, gs = gc.set_labels_groups(name)
        rows.append({"cond": cond, "seed": seed, "set": name, "C": C,
                     **evaluate(clf.predict_proba(Xs)[:, 1], ys, gs, gc.G["n_boot"], gc.G["boot_seed"])})
    return rows


def probe(jobs):
    m, targets, groups = probe_rows()
    enc = encoders()
    rows = Parallel(n_jobs=jobs, verbose=5)(delayed(probe_cell)(c, s, m, targets, groups) for c, s in enc)
    pd.DataFrame([r for rs in rows for r in rs]).to_csv(gc.out_path("g1_probes.csv"), index=False)
    rows = Parallel(n_jobs=jobs, verbose=5)(delayed(ibd_cell)(c, s) for c, s in enc)
    pd.DataFrame([r for rs in rows for r in rs]).to_csv(gc.out_path("g1_ibd.csv"), index=False)


# --- verdicts -------------------------------------------------------------------------------------------------

def verdict_for(r2_c1, r2_c2_last, r2_c2_first):
    """Pre-registered rule on one target: (verdict, ratio, seeds with R^2 rising from layer 0 to 5)."""
    med = float(np.median(r2_c2_last))
    rising = int(np.sum(np.asarray(r2_c2_last) > np.asarray(r2_c2_first)))
    if r2_c1 <= 0:
        return "undefined (R2 of C1 <= 0)", np.nan, rising, med
    ratio = med / r2_c1
    if ratio >= 0.8 and rising >= 4:
        v = "A"
    elif ratio <= 0.5:
        v = "B"
    else:
        v = "between"
    return v, ratio, rising, med


def report():
    p = pd.read_csv(gc.out_path("g1_probes.csv"))
    ibd = pd.read_csv(gc.out_path("g1_ibd.csv"))
    res = {"per_target": {}, "sensitivity_mean_pooling": {}}
    for pooling, key in (("cls", "per_target"), ("mean", "sensitivity_mean_pooling")):
        for t in TARGETS:
            q = p[(p.pooling == pooling) & (p.target == t)]
            c1 = float(q[(q.cond == "C1") & (q.layer == LAST)].r2.iloc[0])
            c2 = q[q.cond == "C2"].pivot_table(index="seed", columns="layer", values="r2")
            v, ratio, rising, med = verdict_for(c1, c2[LAST].to_numpy(), c2[0].to_numpy())
            res[key][t] = {"verdict": v, "R2_C1_L5": c1, "median_R2_C2_L5": med, "ratio": ratio,
                           "seeds_rising_L0_to_L5": rising,
                           "median_R2_C3_L5": float(q[(q.cond == "C3") & (q.layer == LAST)].r2.median()),
                           "median_R2_C4_L5": float(q[(q.cond == "C4") & (q.layer == LAST)].r2.median()),
                           "R2_C5": float(q[q.cond == "C5"].r2.iloc[0])}
    vs = [res["per_target"][t]["verdict"] for t in PRIMARY_TARGETS]
    res["overall"] = vs[0] if len(set(vs)) == 1 else "mixed: " + ", ".join(f"{t}={v}" for t, v in zip(PRIMARY_TARGETS, vs))
    perm = p[p.cond == "C1_permuted_target"]
    res["rule2_permuted_target_max_r2"] = float(perm.r2.max())
    dom = ibd[ibd.set == "agp_cv"].groupby("cond").patient_auroc.median()
    res["glove_check"] = {"median_indomain_patient_auroc": dom.to_dict(),
                          "C3_minus_C2": float(dom["C3"] - dom["C2"]),
                          "within_0.02": bool(abs(dom["C3"] - dom["C2"]) <= 0.02)}
    base = ibd[ibd.cond == "C2"].groupby("set")[["patient_auroc", "sample_auroc"]].median()
    res["random_feature_baseline_C2"] = base.to_dict(orient="index")
    res["timestamp"] = datetime.now().isoformat(timespec="seconds")
    gc.out_path("g1_summary.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.extract:
        extract()
    if a.probe:
        probe(a.jobs)
    if a.report:
        report()


if __name__ == "__main__":
    main()
