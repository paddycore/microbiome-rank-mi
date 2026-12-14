"""Week 1 close-out (EXPLORATORY, not pre-registered): is the epoch-1-vs-10 flip a matter of learning speed, and why
does the head learn more slowly on the pretrained body?

w1_mechanism.py found that D vanishes when the head learns faster: scaling up the centred variation (T1v) or
raising Pope's lr x3 / x10 on raw features shrinks D step by step, with no loss of in-domain AUROC. Two checks
follow, both on raw layer-5 [CLS] features (T0) and Pope's head at its own lr (0.01):

A  Learning curves. Every head (11 bodies x 10 paired seeds, the same heads as w1's T0/pope/paired cells) is trained
   for 60 epochs and scored at every epoch. If the flip is the same dynamics shifted in time, the Pretrained curve
   should rise later and peak later than the IBD-adapted one, and fall after its own peak as the IBD-adapted curve
   does after epoch 1.

B  Where the disease signal sits. For each body, on the AGP training rows: dmu = mean(IBD) - mean(control) and the
   covariance C with eigenvalues lam_1 >= lam_2 >= ... For a head trained by gradient descent, the speed along a
   direction grows with the input variance along it, so the candidates are
     var_dmu    dmu_hat' C dmu_hat, the variance along the disease direction (absolute: it is what the lr acts on)
     var_rel    var_dmu / mean(lam)
     pc_dmu     the principal component holding the largest share of dmu (1 = top)
     share_pc1  share of dmu's squared norm on PC1
     norm_dmu   ||dmu||;  sep = norm_dmu / sqrt(var_dmu), the separation along dmu
     rms        sqrt(trace C), the overall centred scale
   Spearman correlations across bodies (all 11, and the 10 IBD-adapted bodies alone) against each body's Δ and its
   AUROC at epoch 1. With n = 11 these describe, they do not test.

    python src/w1_speed.py --train --jobs 6    # about 10 min on an 8-core laptop; scores -> heavy dir
    python src/w1_speed.py --analyze           # -> results/mech/w1s_*, figures/fig_w1s_curves.png
--seeds and --epochs exist for the smoke test.
"""
import argparse
import json
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.stats import spearmanr

import gates_common as gc
import w1_mechanism as w1
from e5b_head import predict_ibd, train_head
from gate_eval import auroc_rows, patient_means, patient_table

SETS = ["hmp2", "risk_ileum", "risk_rectum", "hv", "agp_holdout"]
METRICS = ["var_dmu", "var_rel", "pc_dmu", "share_pc1", "norm_dmu", "sep", "rms"]


def score_file():
    return gc.heavy_path("w1s_curves_T0_pope_paired.npz")


def run_curve(body, seed, epochs):
    torch.set_num_threads(1)
    Xtr, ytr, sets = w1.body_sets(body)
    Xtr, sets = Xtr.astype(np.float32), {k: v.astype(np.float32) for k, v in sets.items()}
    scores = {k: np.empty((epochs + 1, len(v)), dtype=np.float32) for k, v in sets.items()}

    def record(epoch, h):
        for k, v in sets.items():
            scores[k][epoch] = predict_ibd(h, v)

    cfg = replace(w1.HEADS["pope"], epochs=epochs)
    train_head(Xtr, ytr, cfg, w1.torch_seed(body, seed, "paired"), on_epoch=record)
    return scores


def train(seeds, epochs, jobs):
    path = score_file()
    if path.exists():
        z = np.load(path)
        if sorted(set(z["seeds"].tolist())) == list(seeds) and z["hmp2"].shape[1] == epochs + 1:
            print("cached", flush=True)
            return
    grid = [(b, s) for b in w1.BODIES for s in seeds]
    import w1_speed as m      # by reference, so each worker keeps its feature cache
    res = Parallel(n_jobs=jobs)(delayed(m.run_curve)(b, s, epochs) for b, s in grid)
    arrays = {"bodies": np.array([b for b, _ in grid]), "seeds": np.array([s for _, s in grid])}
    for k in gc.EVAL_SETS:
        arrays[k] = np.stack([r[k] for r in res])           # (heads, epochs + 1, n)
    np.savez_compressed(path, **arrays)
    print(f"{datetime.now():%H:%M:%S} {len(grid)} heads x {epochs} epochs", flush=True)


# --- A: curves -------------------------------------------------------------------------------------------------

def curves():
    """Long table: set, body, seed, epoch, patient-level AUROC."""
    z = np.load(score_file())
    bodies, seeds = z["bodies"].astype(str), z["seeds"].astype(int)
    rows = []
    for st in SETS:
        y, g = gc.set_labels_groups(st)
        codes, plab = patient_table(y, g)
        S = z[st].astype(np.float64)                                   # (heads, E, n)
        H, E, n = S.shape
        a = auroc_rows(plab, patient_means(S.reshape(-1, n), codes, len(plab))).reshape(H, E)
        for i in range(H):
            rows += [{"set": st, "body": bodies[i], "seed": seeds[i], "epoch": e, "auroc": a[i, e]} for e in range(E)]
    return pd.DataFrame(rows)


def curve_summary(c):
    """Per set and model group: mean curve (IBD-adapted = mean over the 10 bodies), its peak, and AUROC at key epochs."""
    c = c.assign(group=np.where(c.body == gc.PRETRAINED, "Pretrained", "IBD-adapted"))
    m = c.groupby(["set", "group", "epoch"]).auroc.mean().reset_index()
    E = int(c.epoch.max())
    keys = [e for e in (0, 1, 2, 5, 10, 20, 30, E) if e <= E]
    rows = []
    for (st, grp), g in m.groupby(["set", "group"]):
        g = g.set_index("epoch").auroc
        r = {"set": st, "group": grp, "peak_epoch": int(g.idxmax()), "peak_auroc": float(g.max()),
             "fall_after_peak": float(g.max() - g.iloc[-1])}
        r.update({f"e{e}": float(g.loc[e]) for e in keys})
        rows.append(r)
    return pd.DataFrame(rows), m


# --- B: disease direction -----------------------------------------------------------------------------------------

def direction_geometry():
    rows = []
    for b in w1.BODIES:
        X, y, _ = w1.body_sets(b)
        X = X.astype(np.float64)
        C = np.cov(X, rowvar=False)
        lam, U = np.linalg.eigh(C)
        lam, U = lam[::-1].clip(0), U[:, ::-1]
        dmu = X[y == 1].mean(0) - X[y == 0].mean(0)
        nd = np.linalg.norm(dmu)
        dh = dmu / nd
        share = (U.T @ dh) ** 2
        v = float(dh @ C @ dh)
        rows.append({"body": b, "var_dmu": v, "var_rel": v / lam.mean(), "pc_dmu": int(share.argmax()) + 1,
                     "share_pc1": float(share[0]), "norm_dmu": float(nd), "sep": float(nd / np.sqrt(v)),
                     "rms": float(np.sqrt(lam.sum())), "share_top5": float(share[:5].sum())})
    return pd.DataFrame(rows)


def correlations(c, geo):
    """Spearman across bodies of each metric against the body's Δ (mean over seeds) and its AUROC at epoch 1."""
    per = c[c.epoch.isin([w1.E1, w1.E10])].pivot_table(index=["set", "body"], columns="epoch", values="auroc")
    per = per.assign(delta=per[w1.E10] - per[w1.E1], auroc_e1=per[w1.E1]).reset_index()
    per = per.merge(geo, on="body")
    rows = []
    for st, g in per.groupby("set"):
        for scope, q in (("all 11", g), ("ens only", g[g.body != gc.PRETRAINED])):
            for mtr in METRICS:
                for target in ("delta", "auroc_e1"):
                    rho, p = spearmanr(q[mtr], q[target])
                    rows.append({"set": st, "bodies": scope, "metric": mtr, "target": target, "rho": rho, "p": p,
                                 "n": len(q)})
    return pd.DataFrame(rows), per


# --- report --------------------------------------------------------------------------------------------------------

def figure(m, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    COL = {"Pretrained": "#2a78d6", "IBD-adapted": "#eb6834"}
    c = c.assign(group=np.where(c.body == gc.PRETRAINED, "Pretrained", "IBD-adapted"))
    per_seed = c.groupby(["set", "group", "seed", "epoch"]).auroc.mean().reset_index()   # IBD: mean over bodies
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURFACE)
    for ax, st in zip(axes.flat, SETS):
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for e in (w1.E1, w1.E10):
            ax.axvline(e, color=INK2, lw=0.8, ls=(0, (3, 3)))
        for grp, col in COL.items():
            q = per_seed[(per_seed["set"] == st) & (per_seed.group == grp)].pivot_table(index="epoch", columns="seed",
                                                                                         values="auroc")
            ax.fill_between(q.index, q.min(axis=1), q.max(axis=1), color=col, alpha=0.18, lw=0)
            mm = m[(m["set"] == st) & (m.group == grp)]
            ax.plot(mm.epoch, mm.auroc, color=col, lw=2, label=grp)
        ax.set_title(gc.SET_NAMES[st], loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("head epoch", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("patient-level AUROC", fontsize=8.5, color=INK2)
    last = axes.flat[len(SETS)]
    last.axis("off")
    hd, lb = axes.flat[0].get_legend_handles_labels()
    last.legend(hd, lb, frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    last.text(0, 0.55, "Raw layer-5 [CLS], Pope's head at lr 0.01.\nLine: mean over 10 seeds (IBD-adapted: also over\n"
              "ens1..ens10). Band: min-max over seeds.\nDashed: epochs 1 and 10, the window D uses.",
              fontsize=8, color=INK2, va="top", transform=last.transAxes)
    fig.suptitle("Week 1 close-out (exploratory): learning curves of Pope's head, 60 epochs", x=0.01, ha="left",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    (gc.ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(gc.ROOT / "figures" / "fig_w1s_curves.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summary(cs, geo, cor, n_seeds):
    L = ["# Week 1 close-out (EXPLORATORY): learning speed and the disease direction", "",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/w1_speed.py`. Not pre-registered. Raw layer-5 [CLS], "
         f"Pope's head at lr 0.01, {n_seeds} paired seeds; the heads are w1's T0/pope/paired heads, trained longer. "
         "Patient-level AUROC._", "", "## A. Learning curves (mean curve per group)", ""]
    ecols = [k for k in cs.columns if k.startswith("e") and k[1:].isdigit()]
    L += ["| set | group | peak epoch | peak AUROC | fall from peak to last epoch | " + " | ".join(ecols) + " |",
          "|---|---|---|---|---|" + "---|" * len(ecols)]
    for _, r in cs.sort_values(["set", "group"], ascending=[True, False]).iterrows():
        L.append(f"| {gc.SET_NAMES[r['set']]} | {r.group} | {r.peak_epoch} | {r.peak_auroc:.3f} | "
                 f"{r.fall_after_peak:+.3f} | " + " | ".join(f"{r[k]:.3f}" for k in ecols) + " |")
    L += ["", "## B. Where the disease direction sits (AGP training rows)", "",
          "| body | var along dmu | / mean eigenvalue | PC holding most of dmu | share on PC1 | share on top 5 | "
          "norm of dmu | separation | centred RMS |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in geo.iterrows():
        L.append(f"| {r.body} | {r.var_dmu:.4g} | {r.var_rel:.2f} | {r.pc_dmu} | {r.share_pc1:.3f} | "
                 f"{r.share_top5:.3f} | {r.norm_dmu:.4g} | {r.sep:.3f} | {r.rms:.4g} |")
    L += ["", "## C. Spearman across bodies (descriptive; n = 11 or 10)", "",
          "| set | bodies | target | " + " | ".join(METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    for (st, sc, tg), g in cor.groupby(["set", "bodies", "target"]):
        g = g.set_index("metric")
        L.append(f"| {gc.SET_NAMES[st]} | {sc} | {tg} | " + " | ".join(f"{g.loc[k, 'rho']:+.2f}" for k in METRICS) + " |")
    L += ["", "![curves](../../figures/fig_w1s_curves.png)", ""]
    w1.out("w1s_summary.md").write_text("\n".join(L) + "\n")


def analyze():
    c = curves()
    c.to_csv(w1.out("w1s_curves.csv"), index=False)
    cs, m = curve_summary(c)
    cs.to_csv(w1.out("w1s_curve_summary.csv"), index=False)
    geo = direction_geometry()
    geo.to_csv(w1.out("w1s_direction.csv"), index=False)
    cor, per = correlations(c, geo)
    cor.to_csv(w1.out("w1s_correlations.csv"), index=False)
    per.to_csv(w1.out("w1s_per_body.csv"), index=False)
    figure(m, c)
    summary(cs, geo, cor, c.seed.nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=len(gc.G["g2"]["seeds"]))
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    if a.train:
        train(list(range(a.seeds)), a.epochs, a.jobs)
        w1.out("w1s_config.json").write_text(json.dumps({"exploratory": True, "head": "pope (lr 0.01)",
            "features": "raw layer-5 CLS", "bodies": w1.BODIES, "seeds": list(range(a.seeds)), "epochs": a.epochs,
            "torch_seed": "seed (paired)"}, indent=2))
    if a.analyze:
        analyze()
        print(w1.out("w1s_summary.md").read_text())


if __name__ == "__main__":
    main()
