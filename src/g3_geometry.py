"""Gate 3: geometry of the layer-5 [CLS] features, whitening, and the ridge path (prereg/gates_v1.md).

  part a  (always)  per body, on the AGP 80% part: mean norm, spectrum, participation ratio, where Δμ_train sits in the
                    spectrum, cosine(Δμ_train, Δμ_HMP2)                      -> results/gates/g3a_geometry.csv
  part b  (only if G2 on HMP2 is a full or partial pass) heads re-trained on T1/T2/T3 features (src/g2_heads.py
                    --transform), D under each transform, verdict              -> results/gates/g3b_*.csv
  part c  (same condition) epoch-by-epoch match of the head's effective linear weight to the L2 logistic path
                                                                               -> results/gates/g3c_ridge_path.csv

    python src/g3_geometry.py --part a
    python src/g3_geometry.py --part b c        (runs only when results/gates/g2_D.csv allows it)
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from g2_heads import BIG, BODIES, SEEDS, analyze, cls5, train
from gate_common import RESULTS, agp_split, eval_sets, load_patients, md_table, set_labels_and_patients

CS = np.logspace(-5, 2, 29)


def class_mean_diff(X, y, pid=None):
    """IBD mean − control mean; with pid, class means are taken over patient means."""
    if pid is not None:
        codes, _ = pd.factorize(pd.Series(pid))
        G = codes.max() + 1
        X = np.stack([np.bincount(codes, weights=X[:, j], minlength=G) for j in range(X.shape[1])], 1) / \
            np.bincount(codes, minlength=G)[:, None]
        y = np.bincount(codes, weights=y, minlength=G) / np.bincount(codes, minlength=G)
        y = (y > 0.5).astype(int)
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def part_a():
    tr = agp_split()[0]
    y = load_patients("agp_ibd").label.to_numpy()[tr]
    rows = []
    for b in BODIES:
        X = cls5(b, "agp_ibd")[tr].astype(np.float64)
        lam, U = np.linalg.eigh(np.cov(X, rowvar=False))
        lam, U = lam[::-1], U[:, ::-1]
        dmu = class_mean_diff(X, y)
        proj = (U.T @ dmu) ** 2 / (dmu @ dmu)
        rq = float(dmu @ np.cov(X, rowvar=False) @ dmu / (dmu @ dmu))
        r = dict(body=b, mean_norm=float(np.linalg.norm(X, axis=1).mean()),
                 centered_mean_norm=float(np.linalg.norm(X - X.mean(0), axis=1).mean()),
                 total_variance=float(lam.sum()), lambda1=float(lam[0]), lambda1_share=float(lam[0] / lam.sum()),
                 participation_ratio=float(lam.sum() ** 2 / (lam ** 2).sum()),
                 dmu_norm=float(np.linalg.norm(dmu)), dmu_best_pc=int(np.argmax(proj) + 1),
                 dmu_best_pc_cos=float(np.sqrt(proj.max())), dmu_share_top10=float(proj[:10].sum()),
                 dmu_rayleigh=rq, dmu_rayleigh_rank=int((lam >= rq).sum() + 1))
        for key in ("hmp2", "hv", "risk_ileum"):
            c = {"hmp2": "hmp2", "hv": "hv", "risk_ileum": "risk"}[key]
            yt, pid = set_labels_and_patients(key)
            rows_t = eval_sets()[key][1]
            r[f"cos_dmu_train_{key}"] = cos(dmu, class_mean_diff(cls5(b, c)[rows_t].astype(np.float64), yt, pid))
        rows.append(r)
    A = pd.DataFrame(rows)
    A.to_csv(RESULTS / "g3a_geometry.csv", index=False)
    ens = A[A.body != "pre120"].drop(columns="body").median()
    S = pd.concat([A[A.body == "pre120"].assign(body="Pretrained (pre120)"),
                   pd.DataFrame([{"body": "IBD-adapted (median of 10)", **ens.to_dict()}])])
    return A, S


def g2_allows():
    R = pd.read_csv(RESULTS / "g2_D.csv")
    v = R[(R.set == "HMP2") & (R.ids == "primary")].verdict.iloc[0]
    return v in ("full pass", "partial"), v


def part_b(jobs):
    D0 = pd.read_csv(RESULTS / "g2_D.csv")
    out = [D0.assign(transform="T0")]
    for t in ("T1", "T2", "T3"):
        if not (BIG / f"g2_preds_{t}.npz").exists():    # resume: heads already trained
            train(t, jobs)
        out.append(analyze(t)[0].assign(transform=t))
    B = pd.concat(out)
    # validity: AGP hold-out AUROC at epoch 10 (seed mean, sample level) after T3 vs T0
    curves = {t: pd.read_csv(RESULTS / f"g2_curves{'' if t == 'T0' else '_' + t}.csv") for t in ("T0", "T3")}
    hold = {t: c[(c.set == "AGP-IBD hold-out") & (c.epoch == 10)].groupby("group").auroc_sample.mean()
            for t, c in curves.items()}
    drop = {g: hold["T0"][g] - hold["T3"][g] for g in ("Pretrained", "IBD-adapted")}
    valid = max(drop.values()) <= 0.05
    if not valid:
        for t in ("T3x10", "T3pc"):
            if not (BIG / f"g2_preds_{t}.npz").exists():
                train(t, jobs)
            B = pd.concat([B, analyze(t)[0].assign(transform=t)])
    B.to_csv(RESULTS / "g3b_transforms.csv", index=False)
    return B, {s: verdict_b(B, s, valid) for s in ("HMP2", "RISK ileum")}, drop


def verdict_b(B, set_name, valid):
    h = lambda t: B[(B["transform"] == t) & (B.set == set_name) & (B.ids == "primary")].iloc[0]
    raw = h("T0").D
    incl = lambda r: r.ci_lo <= 0 <= r.ci_hi
    t1, t3 = h("T1"), h("T3")
    if t1.D <= 0.3 * raw and incl(t1):
        return "1 Scale"
    if not valid:
        return "T3 inconclusive (in-domain AUROC fell > 0.05); see T3x10 / T3pc"
    if t3.D <= 0.3 * raw and incl(t3):
        return "2 Spectral"
    if t3.D > 0.5 * raw and not incl(t3):
        return "3 Still a puzzle"
    return "Borderline"


def effective_weight(state, X):
    """Mean over rows of d(logit1 - logit0)/dx for E5b's MLP head (eval mode)."""
    W1, b1 = torch.tensor(state["1.weight"], dtype=torch.float32), torch.tensor(state["1.bias"], dtype=torch.float32)
    W2 = torch.tensor(state["4.weight"], dtype=torch.float32)
    x = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    h = F.gelu(x @ W1.T + b1)
    logit = h @ W2.T
    (logit[:, 1] - logit[:, 0]).sum().backward()
    return (x.grad.mean(0)).numpy()


def part_c():
    tr = agp_split()[0]
    y = load_patients("agp_ibd").label.to_numpy()[tr]
    rows = []
    for b in BODIES:
        X = cls5(b, "agp_ibd")[tr]
        W = np.stack([LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y).coef_[0] for C in CS])
        Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
        for s in SEEDS:
            z = np.load(BIG / "g2_heads" / f"{b}_s{s}.npz")
            for e in range(1, 21):
                st = {k.split(".", 1)[1]: z[k].astype(np.float32) for k in z.files if k.startswith(f"e{e}.")}
                w = effective_weight(st, X)
                c = Wn @ (w / np.linalg.norm(w))
                rows.append(dict(body=b, seed=s, epoch=e, best_C=float(CS[np.argmax(c)]), max_cos=float(c.max())))
    P = pd.DataFrame(rows)
    P.to_csv(RESULTS / "g3c_ridge_path.csv", index=False)
    P["group"] = np.where(P.body == "pre120", "Pretrained", "IBD-adapted")
    T = P.groupby(["group", "epoch"]).agg(median_max_cos=("max_cos", "median"), median_best_C=("best_C", "median"))
    ok = {g: bool((T.loc[g].loc[1:10].median_max_cos >= 0.9).all()) for g in ("Pretrained", "IBD-adapted")}
    return P, T, ok


def write(A, S, b=None, c=None, allowed=None):
    L = ["# Gate 3: geometry, whitening, ridge path\n", "Pre-registration: `prereg/gates_v1.md`. Script: "
         "`src/g3_geometry.py`.\n", f"Scope: G2 (HMP2) verdict = **{allowed[1]}** → "
         + ("parts a, b and c run." if allowed[0] else "only part a is pre-registered for this outcome (parts b and c are conditional on a full or partial G2 pass).") + "\n",
         "## Part a: geometry of the AGP 80% layer-5 [CLS] features\n",
         md_table(S[["body", "mean_norm", "centered_mean_norm", "total_variance", "lambda1_share", "participation_ratio",
                     "dmu_norm", "dmu_best_pc", "dmu_best_pc_cos", "dmu_share_top10", "dmu_rayleigh_rank",
                     "cos_dmu_train_hmp2", "cos_dmu_train_hv", "cos_dmu_train_risk_ileum"]]),
         "\nPer body: `g3a_geometry.csv`. Δμ = IBD mean − control mean; test-cohort Δμ uses patient means. "
         "`dmu_rayleigh_rank` = how many eigenvalues are ≥ Δμᵀ Σ Δμ / ‖Δμ‖² (+1).\n"]
    if b is not None:
        B, v, drop = b
        L += [("## EXPLORATORY (outside prereg v1): " if not allowed[0] else "## ") + "Part b: transforms\n",
              *([f"Run although G2 (HMP2) was not a full or partial pass, because RISK ileum (real IDs) was a full "
                 "pass. Not a pre-registered result; the verdict rule is applied to both cohorts for information.\n"]
                if not allowed[0] else []),
              "Verdict by the G3 rule: " + "; ".join(f"**{k}: {x}**" for k, x in v.items()) + ".\n",
              "In-domain validity (AGP hold-out AUROC at epoch 10, T0 − T3): "
              + ", ".join(f"{g} {d:+.3f}" for g, d in drop.items()) + " (limit 0.05).\n",
              md_table(B[(B.ids == "primary") & B.set.isin(["HMP2", "RISK ileum", "Halfvarson"])]
                       [["transform", "set", "D", "ci_lo", "ci_hi", "delta_pre_mean", "delta_ibd_mean", "verdict"]])]
    if c is not None:
        P, T, ok = c
        L += [("\n## EXPLORATORY (outside prereg v1): " if not allowed[0] else "\n## ") + "Part c: early stopping vs the L2 path\n",
              "Median over seeds (and bodies for IBD-adapted) of max cos(w_t, w_C):\n", md_table(T.reset_index()),
              "\nmax cos ≥ 0.9 at every epoch 1–10: " + ", ".join(f"{g}: {'yes' if v else 'no'}" for g, v in ok.items())]
    (RESULTS / "g3_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["a"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--exploratory", action="store_true", help="run parts b/c even if G2 does not allow them (labelled)")
    a = ap.parse_args()
    A, S = part_a()
    allowed = g2_allows()
    run = allowed[0] or a.exploratory
    b = part_b(a.jobs) if run and "b" in a.part else None
    c = part_c() if run and "c" in a.part else None
    write(A, S, b, c, allowed)
