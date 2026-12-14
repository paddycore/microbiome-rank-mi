"""Gate 2: E5b's epoch-1 vs epoch-10 flip, re-run with 10 seeds and scored at patient level (prereg/gates_v1.md).

Pretrained = heads on pre120; IBD-adapted = for each seed, one head on each of ens1..ens10 with P(IBD) averaged
(E5b's "ensemble"). Head = E5b's `pope` config unchanged, trained on the AGP 80% part (gate_common.agp_split) for
20 epochs and scored after every epoch.

  python src/g2_heads.py --train      heads -> data/gates/g2_preds.npz, data/gates/g2_heads/ (weights per epoch)
  python src/g2_heads.py --analyze    D, its CI, verdicts -> results/gates/g2_*.csv, g2_summary.md, figure

Transforms of G3 part b reuse this file: --transform T1|T2|T3 (fitted on the AGP 80% part) writes g2_preds_<T>.npz.
"""
import argparse
import json
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from e5_states import state_path
from e5b_head import ALL_MODELS, POPE, predict_ibd, train_head
from gate_common import (BIG, NAMES, RESULTS, agp_split, auroc, eval_sets, md_table, patient_resamples, patient_table,
                         set_labels_and_patients)

BODIES = ["pre120"] + [f"ens{i}" for i in range(1, 11)]
SEEDS = range(10)
EPOCHS = 20
CFG = replace(POPE, epochs=EPOCHS)
SETS = ("agp_holdout", "hmp2", "hv", "risk_ileum")
E1, E10 = 1, 10


def cls5(model, cohort):
    return np.load(state_path(model, cohort))["cls"][:, 5].astype(np.float32)


def transform(name, Xtr):
    """f(X) fitted on the training features: T1 global scale, T2 z-score, T3 ZCA (eps = 1e-3 x mean eigenvalue),
    T3x10 (eps x 10), T3pc (whiten the top-k PCs explaining 95% of variance, drop the rest)."""
    mu = Xtr.mean(0)
    if name == "T0":
        return lambda X: X
    if name == "T1":
        s = np.linalg.norm(Xtr - mu, axis=1).mean()
        return lambda X: (X - mu) / s
    if name == "T2":
        sd = Xtr.std(0)
        return lambda X: (X - mu) / sd
    lam, U = np.linalg.eigh(np.cov(Xtr - mu, rowvar=False))
    lam, U = lam[::-1], U[:, ::-1]
    if name in ("T3", "T3x10"):
        eps = (1e-3 if name == "T3" else 1e-2) * lam.mean()
        W = U @ np.diag(1 / np.sqrt(lam + eps)) @ U.T
        return lambda X: (X - mu) @ W
    if name == "T3pc":
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.95) + 1)
        W = U[:, :k] @ np.diag(1 / np.sqrt(lam[:k]))
        return lambda X: (X - mu) @ W
    raise ValueError(name)


def head_cell(model, seed, tname="T0"):
    torch.set_num_threads(1)
    sets = eval_sets()
    X = {c: cls5(model, c) for c in ("agp_ibd", "hmp2", "hv", "risk")}
    y = np.load(state_path(model, "agp_ibd"))["y"].astype(int)
    tr = agp_split()[0]
    f = transform(tname, X["agp_ibd"][tr].astype(np.float64))
    Xt = {c: f(v.astype(np.float64)).astype(np.float32) for c, v in X.items()}
    preds = {k: np.zeros((EPOCHS + 1, len(r)), np.float32) for k, (_, r) in sets.items()}
    weights = {}

    def record(epoch, head):
        for k, (c, r) in sets.items():
            preds[k][epoch] = predict_ibd(head, Xt[c][r])
        weights[epoch] = {n: p.detach().numpy().astype(np.float16) for n, p in head.state_dict().items()}

    train_head(Xt["agp_ibd"][tr], y[tr], CFG, 1000 * ALL_MODELS.index(model) + seed, on_epoch=record)
    return preds, weights


def train(tname, jobs):
    t0 = time.time()
    grid = [(m, s) for m in BODIES for s in SEEDS]
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(head_cell)(m, s, tname) for m, s in grid)
    out = {}
    for k in SETS:
        out[k] = np.stack([np.stack([res[grid.index((m, s))][0][k] for s in SEEDS]) for m in BODIES])  # (11,10,21,n)
    sfx = "" if tname == "T0" else f"_{tname}"
    np.savez_compressed(BIG / f"g2_preds{sfx}.npz", bodies=BODIES, seeds=list(SEEDS), **out)
    wdir = BIG / f"g2_heads{sfx}"
    wdir.mkdir(exist_ok=True)
    for (m, s), (_, w) in zip(grid, res):
        np.savez_compressed(wdir / f"{m}_s{s}.npz", **{f"e{e}.{n}": v for e, d in w.items() for n, v in d.items()})
    (RESULTS / "g2_config.json").write_text(json.dumps(dict(head=asdict(CFG), seeds=list(SEEDS), bodies=BODIES,
        torch_seed="1000 * index(model in e5b_head.ALL_MODELS) + seed", features="E5 cache, CLS of hidden state 5",
        train_rows="gate_common.agp_split()[0] (AGP 80%, grouped by inferred patient)"), indent=1))
    print(f"{tname}: {len(grid)} heads in {time.time() - t0:.0f}s", flush=True)


# --- analysis --------------------------------------------------------------------------------------------------

def group_scores(P):
    """{model group: (seeds, epochs, n)}: Pretrained = pre120; IBD-adapted = mean over ens1..ens10; and each body."""
    out = {"Pretrained": P[0], "IBD-adapted": P[1:].mean(0)}
    out.update({b: P[i] for i, b in enumerate(BODIES) if i > 0})
    return out


def patient_level(S, y, pid):
    """(seeds, epochs, G) patient scores and (G,) patient labels."""
    _, py, codes = patient_table(S[0, 0], y, pid)
    G = codes.max() + 1
    cnt = np.bincount(codes, minlength=G)
    flat = S.reshape(-1, S.shape[-1])
    ps = np.stack([np.bincount(codes, weights=r, minlength=G) / cnt for r in flat]).reshape(*S.shape[:-1], G)
    return ps, py


def analyze_set(P, key, level=None, n_boot=2000):
    """D for one eval set and ID level, with the per-seed Δ and the cluster-bootstrap CI."""
    y, pid = set_labels_and_patients(key, level)
    gs = group_scores(P)
    pre, py = patient_level(gs["Pretrained"], y, pid)
    ibd, _ = patient_level(gs["IBD-adapted"], y, pid)
    d_seed = lambda ps, ix: np.array([auroc(py[ix], ps[s, E10, ix]) - auroc(py[ix], ps[s, E1, ix])
                                      for s in range(ps.shape[0])])
    allix = np.arange(len(py))
    dp, di = d_seed(pre, allix), d_seed(ibd, allix)
    D = dp.mean() - di.mean()
    boots = []
    for pick in patient_resamples(len(py), n_boot):
        if py[pick].min() == py[pick].max():
            continue
        boots.append(d_seed(pre, pick).mean() - d_seed(ibd, pick).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    excl = lo > 0 or hi < 0
    half = (hi - lo) / 2
    n_pre_up, n_ibd_down = int((dp > 0).sum()), int((di < 0).sum())
    if excl:
        full = D >= 0.10 and n_pre_up >= 8 and n_ibd_down >= 8
        v = "full pass" if full else "partial"
    else:
        v = "inconclusive (CI half-width > 0.15)" if half > 0.15 else "fail"
    return dict(set=NAMES[key], ids=level or "primary", patients=len(py), D=D, ci_lo=lo, ci_hi=hi, ci_half=half,
                delta_pre_mean=dp.mean(), delta_ibd_mean=di.mean(), pre_up_seeds=n_pre_up, ibd_down_seeds=n_ibd_down,
                verdict=v), dp, di


def curves(P, key, level=None):
    """Patient-level AUROC per model group, seed and epoch (long table)."""
    y, pid = set_labels_and_patients(key, level)
    rows = []
    for g, S in group_scores(P).items():
        ps, py = patient_level(S, y, pid)
        for s in range(ps.shape[0]):
            for e in range(ps.shape[1]):
                rows.append(dict(set=NAMES[key], group=g, seed=s, epoch=e, auroc_patient=auroc(py, ps[s, e]),
                                 auroc_sample=auroc(y, S[s, e])))
    return rows


def analyze(tname="T0"):
    sfx = "" if tname == "T0" else f"_{tname}"
    z = np.load(BIG / f"g2_preds{sfx}.npz")
    rows, per_seed, curve = [], [], []
    plan = [(k, None) for k in SETS] + [("hmp2", "coarse70"), ("hmp2", "sample")]
    for key, level in plan:
        r, dp, di = analyze_set(z[key], key, level)
        rows.append(r)
        per_seed += [dict(set=r["set"], ids=r["ids"], seed=s, delta_pretrained=a, delta_ibd_adapted=b)
                     for s, (a, b) in enumerate(zip(dp, di))]
        if level is None:
            curve += curves(z[key], key)
    R, S, C = pd.DataFrame(rows), pd.DataFrame(per_seed), pd.DataFrame(curve)
    R.to_csv(RESULTS / f"g2_D{sfx}.csv", index=False)
    S.to_csv(RESULTS / f"g2_delta_per_seed{sfx}.csv", index=False)
    C.to_csv(RESULTS / f"g2_curves{sfx}.csv", index=False)
    return R, S, C


def body_deltas(C):
    """Secondary: each IBD-adapted body alone, Δ (patient level) averaged over seeds."""
    q = C[C.group.str.startswith("ens")]
    w = q.pivot_table(index=["set", "group", "seed"], columns="epoch", values="auroc_patient")
    d = (w[E10] - w[E1]).groupby(["set", "group"]).mean().unstack("set")
    return d


def figure(C):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=False)
    colors = {"Pretrained": "#eb6834", "IBD-adapted": "#2a78d6"}
    for ax, key in zip(axes, SETS):
        for g, col in colors.items():
            q = C[(C.set == NAMES[key]) & (C.group == g)].pivot_table(index="epoch", columns="seed", values="auroc_patient")
            ax.plot(q.index, q.mean(axis=1), color=col, label=g, lw=2)
            ax.fill_between(q.index, q.min(axis=1), q.max(axis=1), color=col, alpha=0.2, lw=0)
        ax.axvline(E1, color="grey", lw=0.6, ls=":")
        ax.axvline(E10, color="grey", lw=0.6, ls=":")
        ax.set_title(NAMES[key] + (" (inferred IDs)" if key in ("hmp2", "agp_holdout") else ""), fontsize=10)
        ax.set_xlabel("head epoch")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("patient-level AUROC")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("G2: fresh heads on frozen layer-5 [CLS], 10 seeds (line = mean, band = min–max over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "g2_auroc_by_epoch.png", dpi=150)


def summary(R, S, C):
    prim = R[(R.set == "HMP2") & (R.ids == "primary")].iloc[0]
    L = ["# Gate 2: E5b's epoch-1 → epoch-10 flip, 10 seeds, patient level\n",
         "Pre-registration: `prereg/gates_v1.md`. Script: `src/g2_heads.py`. D = mean Δ(Pretrained) − mean Δ(IBD-adapted), "
         "Δ = patient-level AUROC(epoch 10) − AUROC(epoch 1); 95% CI from 2,000 patient-cluster resamples.\n",
         f"**G2 verdict (HMP2, primary): {prim.verdict}.** D = {prim.D:+.3f} [{prim.ci_lo:+.3f}, {prim.ci_hi:+.3f}]; "
         f"Δ(Pretrained) {prim.delta_pre_mean:+.3f} (> 0 in {prim.pre_up_seeds}/10 seeds), Δ(IBD-adapted) "
         f"{prim.delta_ibd_mean:+.3f} (< 0 in {prim.ibd_down_seeds}/10 seeds).\n",
         "## D per cohort\n", md_table(R), "\n## Each IBD-adapted body alone (mean Δ over seeds, patient level)\n",
         md_table(body_deltas(C).reset_index()), "\n## AUROC at epochs 0, 1, 5, 10, 20 (patient level, mean over seeds)\n"]
    q = C[C.epoch.isin([0, 1, 5, 10, 20]) & C.group.isin(["Pretrained", "IBD-adapted"])]
    tab = q.groupby(["set", "group", "epoch"]).auroc_patient.mean().unstack("epoch")
    tab.columns = [f"ep{c}" for c in tab.columns]
    L += [md_table(tab.reset_index()), "\n![AUROC by epoch](g2_auroc_by_epoch.png)\n"]
    (RESULTS / "g2_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:5]))
    print(R.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--transform", default="T0")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.train:
        train(a.transform, a.jobs)
    if a.analyze:
        R, S, C = analyze(a.transform)
        if a.transform == "T0":
            figure(C)
            summary(R, S, C)
        else:
            print(R.to_string(index=False))
