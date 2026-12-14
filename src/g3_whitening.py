"""Gate 3: do feature scale or spectrum explain G2's D? (prereg/gates_v1.md)

Part a (always): geometry of the AGP-IBD training features (layer-5 [CLS]) of pre120 and each ens body: mean norm,
  covariance eigenvalues, participation ratio, where the training class-mean difference Δμ_train sits in the
  spectrum, and cos(Δμ_train, Δμ_test) for every test set.
Part b (only if G2 passed fully or partly): retrain G2's heads (primary design, same seeds) on transformed features.
  Every transform is fitted on the training rows only, then applied to every set; T1-T3 are invertible linear maps,
  so they change the learning path, not the information.
    T0 raw                      G2's own runs (identical computation)
    T1 global scale             centre, then one scalar so the mean norm is sqrt(d)
    T2 standardise              z-score per dimension
    T3 ZCA whitening            covariance -> identity, eps = 1e-3 x mean eigenvalue
  Validity: if T3 lowers the in-domain (AGP hold-out) patient AUROC at epoch 10, averaged over all 20 heads, by more
  than 0.05 from T0, T3 is inconclusive; then, in order, eps x 10, eps x 100, and T3pca (whiten the top-k PCs that
  explain 95% of the variance; the tail keeps the k-th PC's gain) are tried and the first valid one is used.
Part c (with b): L2 logistic regression on raw training features over C in logspace(-5, 2, 36); every epoch's w_t
  (G2's effective direction) is matched to the C with the highest cos(w_t, w_C).

    python src/g3_whitening.py           # parts a, then b and c if G2 allows; results/gates/g3_*.csv, g3_summary.json
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

import gates_common as gc
import g2_heads as g2
from gate_eval import auroc_rows, patient_means, patient_table

G3 = gc.G["g3"]
BODIES = [gc.PRETRAINED] + gc.ADAPTED
TEST_SETS = [s for s in gc.EVAL_SETS if s != "agp_holdout"]


# --- part a ---------------------------------------------------------------------------------------------------

def class_mean_diff(X, y):
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def geometry(body):
    tr, _ = gc.agp_split()
    X = gc.last_cls(body, "agp_ibd")[tr].astype(np.float64)
    y = gc.labels("agp_ibd")[tr]
    Xc = X - X.mean(0)
    lam, U = np.linalg.eigh(np.cov(Xc, rowvar=False))
    lam, U = lam[::-1], U[:, ::-1]
    dmu = class_mean_diff(X, y)
    c = U.T @ dmu / np.linalg.norm(dmu)
    k = np.arange(1, len(lam) + 1)
    row = {"body": body, "mean_norm": float(np.linalg.norm(X, axis=1).mean()),
           "mean_norm_centred": float(np.linalg.norm(Xc, axis=1).mean()),
           "total_variance": float(lam.sum()), "top_eigenvalue_frac": float(lam[0] / lam.sum()),
           "participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum()),
           "dmu_norm": float(np.linalg.norm(dmu)), "dmu_best_pc": int(np.argmax(np.abs(c)) + 1),
           "dmu_frac_top10_pcs": float((c[:10] ** 2).sum()), "dmu_spectral_centroid": float((k * c ** 2).sum()),
           "dmu_rayleigh_over_mean_eig": float((c ** 2 * lam).sum() / lam.mean())}
    for name in TEST_SETS:
        Xs = gc.set_features(body, name).astype(np.float64)
        ys, _ = gc.set_labels_groups(name)
        d = class_mean_diff(Xs, ys)
        row[f"cos_dmu_train_{name}"] = float(dmu @ d / (np.linalg.norm(dmu) * np.linalg.norm(d)))
    return row, lam


def part_a():
    out = [geometry(b) for b in BODIES]
    pd.DataFrame([r for r, _ in out]).to_csv(gc.out_path("g3_geometry.csv"), index=False)
    np.savez_compressed(gc.out_path("g3_spectra.npz"), bodies=np.array(BODIES), eig=np.stack([l for _, l in out]))
    return pd.DataFrame([r for r, _ in out])


# --- transforms -----------------------------------------------------------------------------------------------

def t1(Xtr):
    mu = Xtr.mean(0)
    s = np.sqrt(Xtr.shape[1]) / np.linalg.norm(Xtr - mu, axis=1).mean()
    return lambda X: (X - mu) * s


def t2(Xtr):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    return lambda X: (X - mu) / sd


def zca(eps_mult=None, pca_var=None):
    def fit(Xtr):
        mu = Xtr.mean(0)
        lam, U = np.linalg.eigh(np.cov(Xtr - mu, rowvar=False))
        lam, U = np.clip(lam[::-1], 0, None), U[:, ::-1]
        if pca_var is None:
            gain = 1 / np.sqrt(lam + eps_mult * lam.mean())
        else:
            k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), pca_var) + 1)
            gain = np.where(np.arange(len(lam)) < k, 1 / np.sqrt(np.maximum(lam, 1e-12)), 1 / np.sqrt(lam[k - 1]))
        W = (U * gain) @ U.T
        return lambda X: (X - mu) @ W
    return fit


TRANSFORMS = {"T1": t1, "T2": t2, "T3": zca(G3["zca_eps"])}
T3_FALLBACKS = {f"T3_eps{e:g}": zca(e) for e in G3["zca_fallback_eps"]} | {"T3pca": zca(pca_var=G3["pca_var"])}


def run_transform(name, f, jobs):
    todo = g2.runs("primary")
    out = Parallel(n_jobs=jobs, verbose=2)(delayed(g2.run_head)(b, s, f, None, False) for _, b, s in todo)
    arrays = {"bodies": np.array([b for _, b, _ in todo]), "seeds": np.array([s for _, _, s in todo])}
    for k in gc.EVAL_SETS:
        arrays[f"{k}_p"] = np.stack([o[0][k] for o in out])
    np.savez_compressed(gc.heavy_path(f"g3_scores_{name}.npz"), **arrays)


def indomain_e10(z, index):
    """Mean patient-level AGP hold-out AUROC at epoch 10 over all heads of the primary design."""
    y, g = gc.set_labels_groups("agp_holdout")
    codes, plab = patient_table(y, g)
    pre, ibd = g2.stack_runs(z, index, "agp_holdout", "primary")
    M = np.concatenate([pre[:, g2.E10], ibd[:, g2.E10]])
    return float(auroc_rows(plab, patient_means(M, codes, len(plab))).mean())


def d_under(name):
    z, index = g2.load_scores(gc.heavy_path("g2_scores.npz") if name == "T0" else gc.heavy_path(f"g3_scores_{name}.npz"))
    out = {"indomain_e10": indomain_e10(z, index)}
    for k in TEST_SETS:
        y, g = gc.set_labels_groups(k)
        out[k] = g2.d_statistic(*g2.stack_runs(z, index, k, "primary"), y, g)
    return out


def g3_verdict(raw, t1_, t3_):
    """Pre-registered G3 rule on the primary set (D compared with D_raw from T0)."""
    covers0 = lambda s: s["ci_lo"] <= 0 <= s["ci_hi"]
    r1, r3 = t1_["D"] / raw["D"], t3_["D"] / raw["D"]
    if r1 <= 0.3 and covers0(t1_):
        v = "1 scale"
    elif r3 <= 0.3 and covers0(t3_):
        v = "2 spectral"
    elif r3 > 0.5 and not covers0(t3_):
        v = "3 still a puzzle"
    elif 0.3 < r3 <= 0.5:
        v = "borderline"
    else:
        v = "unclassified (see ratios and CIs)"
    return {"verdict": v, "ratio_T1": r1, "ratio_T3": r3}


# --- part c ---------------------------------------------------------------------------------------------------

def ridge_path(body):
    tr, _ = gc.agp_split()
    X = gc.last_cls(body, "agp_ibd")[tr]
    y = gc.labels("agp_ibd")[tr]
    Cs = np.logspace(*G3["ridge_C_log10"])
    W = np.stack([LogisticRegression(C=C, class_weight="balanced", max_iter=20000, tol=1e-6).fit(X, y).coef_[0]
                  for C in Cs])
    return Cs, W


def part_c(jobs):
    paths = dict(zip(BODIES, Parallel(n_jobs=jobs)(delayed(ridge_path)(b) for b in BODIES)))
    wt = np.load(gc.out_path("g2_wt.npz"))
    index = {(str(b), int(s)): i for i, (b, s) in enumerate(zip(wt["bodies"], wt["seeds"]))}
    rows = []
    for m, b, s in g2.runs("primary"):
        Cs, W = paths[b]
        Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
        for e in range(1, g2.EPOCHS + 1):
            w = wt["w"][index[(b, s)], e]
            cos = Wn @ (w / np.linalg.norm(w))
            j = int(np.argmax(cos))
            rows.append({"model": "Pretrained" if m == "pre" else "IBD-adapted", "body": b, "seed": s, "epoch": e,
                         "max_cos": float(cos[j]), "best_C": float(Cs[j])})
    t = pd.DataFrame(rows)
    t.to_csv(gc.out_path("g3_ridge_path.csv"), index=False)
    med = t.groupby(["model", "epoch"]).agg(max_cos=("max_cos", "median"), best_C=("best_C", "median")).reset_index()
    upto10 = med[med.epoch <= 10]
    per_model = {m: bool((g.max_cos >= 0.9).all()) for m, g in upto10.groupby("model")}
    return {"median_max_cos_by_epoch": med.to_dict(orient="records"), "cos_ge_0.9_every_epoch_to_10": per_model,
            "early_stopping_like_ridge": all(per_model.values())}


# --- main -----------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--smoke-test-all-parts", action="store_true",
                    help="testing only (src/test_gates_smoke.py): run parts b and c whatever G2 says; never for a real run")
    a = ap.parse_args()
    res = {"part_a": part_a().to_dict(orient="records")}
    g2s = json.loads(gc.out_path("g2_summary.json").read_text())
    res["g2_verdict"] = g2s["verdict"]
    if g2s["verdict"] not in ("full pass", "partial pass") and not a.smoke_test_all_parts:
        res["note"] = "G2 did not pass: only part a is run (pre-registered)"
    else:
        for name, f in TRANSFORMS.items():
            run_transform(name, f, a.jobs)
        D = {n: d_under(n) for n in ("T0", *TRANSFORMS)}
        t3_used = "T3"
        if D["T3"]["indomain_e10"] < D["T0"]["indomain_e10"] - 0.05:
            t3_used = None
            for name, f in T3_FALLBACKS.items():
                run_transform(name, f, a.jobs)
                D[name] = d_under(name)
                if D[name]["indomain_e10"] >= D["T0"]["indomain_e10"] - 0.05:
                    t3_used = name
                    break
        res["D"] = D
        res["t3_used"] = t3_used
        p = g2.PRIMARY_SET
        res["verdict"] = (g3_verdict(D["T0"][p], D["T1"][p], D[t3_used][p]) if t3_used
                          else {"verdict": "inconclusive: no whitening variant kept in-domain AUROC within 0.05"})
        res["secondary"] = {k: g3_verdict(D["T0"][k], D["T1"][k], D[t3_used][k]) if t3_used else None
                            for k in TEST_SETS if k != p}
        res["part_c"] = part_c(a.jobs)
        pd.DataFrame([{"transform": n, "set": k, **{c: v[k][c] for c in ("D", "ci_lo", "ci_hi", "mean_delta_pre",
                                                                         "mean_delta_ibd")},
                       "indomain_e10": v["indomain_e10"]} for n, v in D.items() for k in TEST_SETS]) \
            .to_csv(gc.out_path("g3_d.csv"), index=False)
    res["timestamp"] = datetime.now().isoformat(timespec="seconds")
    gc.out_path("g3_summary.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in res if k not in ("part_a", "D")}, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
