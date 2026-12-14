"""Week 3 follow-up (EXPLORATORY): is pre120's below-chance epoch-1 AUROC on RISK a richness or depth shortcut?

w3_direction.py showed that the variance along the disease direction explains only a small part of D: pre120's
epoch-1 head stays below chance on RISK (ileum 0.417, rectum 0.383) even when its disease direction is made as
loud as the IBD-adapted bodies'. Then the epoch-1 head ranks RISK samples by something else. The two simplest
candidates are what every body encodes most strongly (G1): richness (log n_taxa, taxa the model sees) and read
depth (log total reads). No training here: the heads are w1's T0/pope/paired heads (the same as w3's raw cell).

Per set (AGP hold-out, HMP2, Halfvarson, RISK ileum, RISK rectum):
  covariate AUROC     patient-level AUROC of log n_taxa and of log depth alone (patient mean), IBD positive; below
                      0.5 means IBD samples have less of it
  score correlation   Spearman rho between each head's P(IBD) and each covariate (sample level), mean over seeds,
                      for pre120 and for the 10 IBD-adapted bodies, at epochs 1 and 10
  residualised AUROC  each head's logit P(IBD) regressed on [1, log n_taxa, log depth] within the set (no labels
                      used), AUROC and D recomputed on the residuals. If the epoch-1 dip is the shortcut, pre120's
                      epoch-1 AUROC moves to about 0.5 and D shrinks: M_cov = D(raw) - D(residualised), paired
                      bootstrap CI over the same patient resamples.

    python src/w3_shortcut.py       # -> results/mech/w3s_*.csv, w3s_summary.md (seconds to a few minutes)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import gates_common as gc
import w1_mechanism as w1
from gate_eval import auroc_rows, patient_means, patient_resamples, patient_table

SETS = w1.TEST_SETS + ["agp_holdout"]
COVS = ["log_ntaxa", "log_depth"]


def covariates(set_name):
    """(n, 2) [log n_taxa, log depth] in the set's row order."""
    cohort, rows = gc.set_rows(set_name)
    if cohort == "risk":
        arr = np.load(gc.PROCESSED / gc.G["risk_samples"], mmap_mode="r")
        nt = (np.asarray(arr[:, :, 1]) > 0).sum(1).astype(float)
        depth = gc.risk_meta()["depth"].to_numpy(float)
    else:
        m = pd.read_csv(gc.ROOT / "results" / "e5_meta.csv")
        m = m[m["cohort"] == cohort].sort_values("index")
        assert len(m) == len(gc.labels(cohort)), f"{cohort}: e5_meta rows differ from labels"
        nt, depth = m["n_taxa"].to_numpy(float), m["depth"].to_numpy(float)
    return np.c_[np.log(np.maximum(nt, 1)), np.log(np.maximum(depth, 1))][rows]


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def residualise(scores, X):
    """scores (..., n): residuals of logit(score) on [1, X] by OLS, per row."""
    A = np.c_[np.ones(len(X)), X]
    S = logit(scores).reshape(-1, scores.shape[-1])
    beta, *_ = np.linalg.lstsq(A, S.T, rcond=None)
    return (S - (A @ beta).T).reshape(scores.shape)


def analyze(n_boot):
    z = np.load(w1.score_file("T0", "pope", "paired"))
    raw = {k: z[k] for k in z.files}
    res = dict(raw)
    cov_rows, cor_rows, d_rows, m_rows = [], [], [], []
    for set_name in SETS:
        X = covariates(set_name)
        y, g = gc.set_labels_groups(set_name)
        codes, plab = patient_table(y, g)
        pc = patient_means(X.T, codes, len(plab))
        a = auroc_rows(plab, pc)
        cov_rows.append({"set": set_name, "auroc_log_ntaxa": a[0], "auroc_log_depth": a[1],
                         "rho_ntaxa_depth": float(spearmanr(X[:, 0], X[:, 1])[0]), "n_samples": len(y),
                         "n_patients": len(plab)})
        S = raw[set_name]                                           # (heads, 2, n)
        for body in ("pre120", "ens"):
            sel = raw["bodies"] == "pre120" if body == "pre120" else raw["bodies"] != "pre120"
            for e, ep in enumerate((w1.E1, w1.E10)):
                for j, c in enumerate(COVS):
                    rho = [spearmanr(s, X[:, j])[0] for s in S[sel, e]]
                    cor_rows.append({"set": set_name, "body": body, "epoch": ep, "covariate": c,
                                     "rho_mean": float(np.mean(rho)), "rho_min": float(np.min(rho)),
                                     "rho_max": float(np.max(rho))})
        res[set_name] = residualise(S, X).astype(np.float32)

        draws = None if set_name == "agp_holdout" else patient_resamples(plab, n_boot, gc.G["boot_seed"])
        out = {}
        for kind, zz in (("raw", raw), ("residualised", res)):
            A, E, Ab, Eb, _ = w1.set_aurocs(zz, set_name, draws)
            dp, di = w1.estimands(A, E)["perhead"]
            r = {"set": set_name, "scores": kind, "D": float(dp.mean() - di.mean()),
                 "auroc_e1_pre": float(A[0, :, 0].mean()), "auroc_e10_pre": float(A[0, :, 1].mean()),
                 "auroc_e1_ibd": float(A[1:, :, 0].mean()), "auroc_e10_ibd": float(A[1:, :, 1].mean())}
            if draws is not None:
                bp, bi = w1.estimands(Ab, Eb)["perhead"]
                out[kind] = bp.mean(-1) - bi.mean(-1)
                r["ci_lo"], r["ci_hi"] = (float(v) for v in np.percentile(out[kind], [2.5, 97.5]))
            d_rows.append(r)
        if draws is not None:
            mb = out["raw"] - out["residualised"]
            m_rows.append({"set": set_name, "M_cov": d_rows[-2]["D"] - d_rows[-1]["D"],
                           "ci_lo": float(np.percentile(mb, 2.5)), "ci_hi": float(np.percentile(mb, 97.5))})
    cov, cor, d, m = (pd.DataFrame(x) for x in (cov_rows, cor_rows, d_rows, m_rows))
    for name, df in (("covariates", cov), ("correlations", cor), ("d", d), ("m", m)):
        df.to_csv(w1.out(f"w3s_{name}.csv"), index=False)
    return cov, cor, d, m


def summary(cov, cor, d, m, n_boot):
    n_seeds = len(set(np.load(w1.score_file("T0", "pope", "paired"))["seeds"].tolist()))
    L = ["# Week 3 follow-up (EXPLORATORY): richness and depth behind the epoch-1 dip?", "",
         f"Heads: w1 T0/pope/paired (raw layer-5 [CLS], Pope's head, seeds 0-{n_seeds - 1}). Residualised = logit P(IBD) regressed "
         f"on [1, log n_taxa, log depth] within each set, no labels used. CIs: {n_boot:,} patient resamples.", "",
         "## Covariates alone (patient-level AUROC, IBD positive)", "",
         "| set | log n_taxa | log depth | Spearman(n_taxa, depth) | samples / patients |", "|---|---|---|---|---|"]
    for r in cov.itertuples():
        L.append(f"| {r.set} | {r.auroc_log_ntaxa:.3f} | {r.auroc_log_depth:.3f} | {r.rho_ntaxa_depth:+.2f} | "
                 f"{r.n_samples} / {r.n_patients} |")
    L += ["", "## Spearman rho of P(IBD) with each covariate (mean over seeds [min, max])", "",
          "| set | body | epoch | log n_taxa | log depth |", "|---|---|---|---|---|"]
    piv = cor.set_index(["set", "body", "epoch", "covariate"])
    for (s, b, e) in dict.fromkeys(zip(cor["set"], cor["body"], cor["epoch"])):
        cells = [f"{piv.loc[(s, b, e, c), 'rho_mean']:+.2f} [{piv.loc[(s, b, e, c), 'rho_min']:+.2f}, "
                 f"{piv.loc[(s, b, e, c), 'rho_max']:+.2f}]" for c in COVS]
        L.append(f"| {s} | {b} | {e} | {cells[0]} | {cells[1]} |")
    L += ["", "## AUROC and D, raw vs residualised scores", "",
          "| set | scores | pre120 e1 | pre120 e10 | ens e1 | ens e10 | D [95% CI] |", "|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        ci = f" [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" if pd.notna(getattr(r, "ci_lo", np.nan)) else ""
        L.append(f"| {r.set} | {r.scores} | {r.auroc_e1_pre:.3f} | {r.auroc_e10_pre:.3f} | {r.auroc_e1_ibd:.3f} | "
                 f"{r.auroc_e10_ibd:.3f} | {r.D:+.3f}{ci} |")
    L += ["", "## M_cov = D(raw) - D(residualised), paired bootstrap", "", "| set | M_cov [95% CI] |", "|---|---|"]
    for r in m.itertuples():
        L.append(f"| {r.set} | {r.M_cov:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    w1.out("w3s_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=gc.G["n_boot"])
    a = ap.parse_args()
    cov, cor, d, m = analyze(a.n_boot)
    summary(cov, cor, d, m, a.n_boot)
    print(w1.out("w3s_summary.md").read_text())


if __name__ == "__main__":
    main()
