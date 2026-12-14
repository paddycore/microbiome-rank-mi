"""Week 2 (EXPLORATORY, not pre-registered): does the learning-speed account hold on a second model, Micro16S?

E9 trained Pope's head on three frozen Micro16S bodies (pre = pretrained transformer, rand = the same architecture
randomly initialised, bag = abundance-weighted mean of the ASV embeddings; 256-d, z-scored with AGP training
statistics). On HMP2 the heads fell below chance at epoch 1 (0.44 pre, 0.30 rand) and recovered later; on
Halfvarson they peaked after 2-5 epochs and fell. Week 1 traced Pope's epoch-1-vs-10 flip to how fast the head
learns, so two checks here:

A  Disease-direction geometry per body (as in w1_speed): variance along dmu, the PC that holds it, separation.
B  Learning rate x1, x3, x10 (Pope's head, 10 seeds, 30 epochs, every epoch scored). If the curves are one dynamic
   run at different speeds, they collapse when plotted against effective time = epoch x lr multiple, and the
   epoch-1 dip on HMP2 moves earlier (and out of the epoch-1 window) as lr grows.

Features: data/processed/features/e9_<body>_<cohort>.npz from e9_micro16s_heads.py --extract (cohorts AGP-IBD, HMP2,
Halfvarson). Standardised here with the training rows of the gates' grouped AGP split (E9 used its own 80% split).
Patient-level AUROC with the gates' subject tables.

    python src/w2_micro16s.py --train --jobs 6    # ~5 min
    python src/w2_micro16s.py --analyze           # -> results/mech/w2m_*, figures/fig_w2m_lr.png
"""
import argparse
from dataclasses import replace
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

import gates_common as gc
import pope_model as pm
import w1_mechanism as w1
from e5b_head import POPE, predict_ibd, train_head
from gate_eval import auroc_rows, boot_auroc_rows, patient_means, patient_resamples, patient_table
from w2_swap import direction_metrics

BODIES = ["pre", "rand", "bag"]
LR_MULT = [1, 3, 10]
SETS = ["hmp2", "hv", "agp_holdout"]
COHORT = {"hmp2": "hmp2", "hv": "hv", "agp_holdout": "agp_ibd"}


def feature_file(body, cohort):
    return pm.path("features_dir") / f"e9_{body}_{cohort}.npz"


@lru_cache(maxsize=None)
def raw(body, cohort):
    z = np.load(feature_file(body, cohort))
    assert (z["y"].astype(int) == gc.labels(cohort)).all(), f"{body}/{cohort}: labels differ from the gates' labels"
    return z["X"].astype(np.float64)


@lru_cache(maxsize=None)
def standardised(body):
    """(X_train, y_train, {set: X}) z-scored with the AGP training rows."""
    tr, ho = gc.agp_split()
    A = raw(body, "agp_ibd")
    mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-8
    f = lambda X: ((X - mu) / sd).astype(np.float32)
    sets = {"hmp2": f(raw(body, "hmp2")), "hv": f(raw(body, "hv")), "agp_holdout": f(A[ho])}
    return f(A[tr]), gc.labels("agp_ibd")[tr], sets


def run_head(body, mult, seed, epochs):
    torch.set_num_threads(1)
    Xtr, ytr, sets = standardised(body)
    scores = {k: np.empty((epochs + 1, len(v)), dtype=np.float32) for k, v in sets.items()}

    def record(epoch, h):
        for k, v in sets.items():
            scores[k][epoch] = predict_ibd(h, v)

    train_head(Xtr, ytr, replace(POPE, epochs=epochs, lr=POPE.lr * mult), seed, on_epoch=record)
    return scores


def score_file():
    return gc.heavy_path("w2m_scores.npz")


def train(seeds, epochs, jobs):
    grid = [(b, m, s) for b in BODIES for m in LR_MULT for s in seeds]
    import w2_micro16s as me      # by reference, so each worker keeps its feature cache
    res = Parallel(n_jobs=jobs)(delayed(me.run_head)(b, m, s, epochs) for b, m, s in grid)
    arrays = {"bodies": np.array([b for b, _, _ in grid]), "mult": np.array([m for _, m, _ in grid]),
              "seeds": np.array([s for _, _, s in grid])}
    for k in SETS:
        arrays[k] = np.stack([r[k] for r in res])
    np.savez_compressed(score_file(), **arrays)
    print(f"{datetime.now():%H:%M:%S} {len(grid)} heads x {epochs} epochs", flush=True)


def curves():
    z = np.load(score_file())
    rows = []
    for st in SETS:
        y, g = gc.set_labels_groups(st)
        codes, plab = patient_table(y, g)
        S = z[st].astype(np.float64)
        H, E, n = S.shape
        a = auroc_rows(plab, patient_means(S.reshape(-1, n), codes, len(plab))).reshape(H, E)
        for i in range(H):
            rows += [{"set": st, "body": str(z["bodies"][i]), "mult": int(z["mult"][i]), "seed": int(z["seeds"][i]),
                      "epoch": e, "auroc": a[i, e]} for e in range(E)]
    return pd.DataFrame(rows)


def deltas(n_boot):
    """Δ = AUROC(e10) - AUROC(e1) per body and lr, and D(pre vs rand), D(pre vs bag) at each lr, patient level."""
    z = np.load(score_file())
    keys = list(zip(z["bodies"].astype(str), z["mult"].astype(int), z["seeds"].astype(int)))
    seeds = sorted({k[2] for k in keys})
    idx = {k: i for i, k in enumerate(keys)}
    cells = [(b, m) for m in LR_MULT for b in BODIES]
    rows = []
    for st in ("hmp2", "hv"):
        y, g = gc.set_labels_groups(st)
        codes, plab = patient_table(y, g)
        X = z[st][[idx[(b, m, s)] for b, m in cells for s in seeds]][:, [w1.E1, w1.E10]].astype(np.float64)
        pm_ = patient_means(X.reshape(-1, X.shape[-1]), codes, len(plab))
        A = auroc_rows(plab, pm_).reshape(len(cells), len(seeds), 2)
        draws = patient_resamples(plab, n_boot, gc.G["boot_seed"])
        Ab = boot_auroc_rows(pm_, plab, draws).reshape(-1, len(cells), len(seeds), 2)
        dl, dlb = (A[..., 1] - A[..., 0]).mean(-1), (Ab[..., 1] - Ab[..., 0]).mean(-1)
        for m in LR_MULT:
            j = {b: cells.index((b, m)) for b in BODIES}
            for b in BODIES:
                r = {"set": st, "mult": m, "body": b, "delta": dl[j[b]], "auroc_e1": A[j[b], :, 0].mean(),
                     "auroc_e10": A[j[b], :, 1].mean()}
                if b != "pre":
                    r["D_pre_vs_body"] = dl[j["pre"]] - dl[j[b]]
                    r["ci_lo"], r["ci_hi"] = np.percentile(dlb[:, j["pre"]] - dlb[:, j[b]], [2.5, 97.5])
                rows.append(r)
    d = pd.DataFrame(rows)
    # validity (w1's rule): in-domain AGP hold-out patient AUROC at epoch 10 may not fall by more than 0.05 against
    # lr x1 on the same body; otherwise Δ and D at that lr are not read
    c = curves_cache()
    e10 = c[(c["set"] == "agp_holdout") & (c.epoch == w1.E10)].groupby(["body", "mult"]).auroc.mean()
    d["agp_e10"] = [e10[(b, m)] for b, m in zip(d.body, d.mult)]
    d["agp_drop_vs_x1"] = [e10[(b, 1)] - e10[(b, m)] for b, m in zip(d.body, d.mult)]
    d["valid"] = d.agp_drop_vs_x1 <= 0.05
    return d


@lru_cache(maxsize=None)
def curves_cache():
    return curves()


def geometry():
    tr, _ = gc.agp_split()
    y = gc.labels("agp_ibd")[tr]
    rows = []
    for b in BODIES:
        Xr = raw(b, "agp_ibd")[tr]
        Xs = standardised(b)[0]
        rows.append({"body": b, "features": "raw", **direction_metrics(Xr, y)})
        rows.append({"body": b, "features": "standardised", **direction_metrics(Xs, y)})
    return pd.DataFrame(rows)


def figure(c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    BLUES = {1: "#9ec5f4", 3: "#2a78d6", 10: "#0d3b7a"}          # one hue, light -> dark = slow -> fast
    m = c[c.epoch > 0].groupby(["set", "body", "mult", "epoch"]).auroc.mean().reset_index()
    fig, axes = plt.subplots(len(SETS), len(BODIES), figsize=(12, 8.4), sharex=True, facecolor=SURFACE)
    for i, st in enumerate(SETS):
        for j, b in enumerate(BODIES):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
            for mult, col in BLUES.items():
                q = m[(m["set"] == st) & (m.body == b) & (m.mult == mult)]
                ax.plot(q.epoch * mult, q.auroc, color=col, lw=2, label=f"lr x{mult}")
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(f"Micro16S {b}", loc="left", fontsize=9.5, color=INK)
            if j == 0:
                ax.set_ylabel(f"{gc.SET_NAMES[st]}\npatient-level AUROC", fontsize=8.5, color=INK2)
            if i == len(SETS) - 1:
                ax.set_xlabel("effective time = epoch x lr multiple (log)", fontsize=8, color=INK2)
    hd, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(hd, lb, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=3,
               labelcolor=INK)
    fig.suptitle("Week 2 (exploratory): Micro16S heads at three learning rates, against effective time", x=0.01,
                 ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.01, "If the curves are one dynamic at different speeds, the three lines overlap. "
             f"Mean over {c.seed.nunique()} seeds; "
             "Pope's head on z-scored features.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    (gc.ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(gc.ROOT / "figures" / "fig_w2m_lr.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summary(c, d, geo, n_boot):
    L = ["# Week 2 (EXPLORATORY): Micro16S, learning rate and the disease direction", "",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/w2_micro16s.py`. Not pre-registered. Pope's head on "
         f"z-scored E9 features, {c.seed.nunique()} seeds; patient-level AUROC; CI from {n_boot:,} patient resamples._", "",
         "## A. Disease direction (AGP training rows)", "",
         "| body | features | var along dmu | / mean eigenvalue | PC holding most of dmu | share on PC1 | separation | PR |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in geo.iterrows():
        L.append(f"| {r.body} | {r.features} | {r.var_dmu:.3g} | {r.var_rel:.1f} | {r.pc_dmu} | {r.share_pc1:.3f} | "
                 f"{r.sep:.3f} | {r.pr:.1f} |")
    m = c.groupby(["set", "body", "mult", "epoch"]).auroc.mean().reset_index()
    E = int(c.epoch.max())
    ep = [e for e in (0, 1, 2, 3, 5, 10, 20, E) if e <= E]
    L += ["", "## B. Mean curves (patient-level AUROC by epoch)", "",
          "| set | body | lr | peak epoch | " + " | ".join(f"e{e}" for e in ep) + " |", "|---|---|---|---|" + "---|" * len(ep)]
    for (st, b, mult), g in m.groupby(["set", "body", "mult"]):
        g = g.set_index("epoch").auroc
        L.append(f"| {gc.SET_NAMES[st]} | {b} | x{mult} | {int(g.idxmax())} | " + " | ".join(f"{g.loc[e]:.3f}" for e in ep) + " |")
    L += ["", "## C. Δ = AUROC(e10) − AUROC(e1), and D(pre vs body)", "",
          "| set | lr | body | Δ | AUROC e1 → e10 | D(pre vs body) | AGP hold-out e10 (drop vs x1) | valid |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        dd = "" if r.body == "pre" else f"{r.D_pre_vs_body:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
        L.append(f"| {gc.SET_NAMES[r['set']]} | x{r.mult} | {r.body} | {r.delta:+.3f} | {r.auroc_e1:.3f} → "
                 f"{r.auroc_e10:.3f} | {dd} | {r.agp_e10:.3f} ({r.agp_drop_vs_x1:+.3f}) | {'yes' if r.valid else 'NO'} |")
    L += ["", "valid: the AGP hold-out AUROC at epoch 10 fell by at most 0.05 against lr x1 on the same body "
          "(w1's rule); Δ and D on rows marked NO are not read."]
    L += ["", "![Micro16S](../../figures/fig_w2m_lr.png)", ""]
    w1.out("w2m_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=gc.G["n_boot"])
    a = ap.parse_args()
    if a.train:
        train(list(range(a.seeds)), a.epochs, a.jobs)
    if a.analyze:
        c = curves_cache()
        c.to_csv(w1.out("w2m_curves.csv"), index=False)
        d = deltas(a.n_boot)
        d.to_csv(w1.out("w2m_d.csv"), index=False)
        geo = geometry()
        geo.to_csv(w1.out("w2m_geometry.csv"), index=False)
        figure(c)
        summary(c, d, geo, a.n_boot)
        print(w1.out("w2m_summary.md").read_text())


if __name__ == "__main__":
    main()
