"""Week 3 (EXPLORATORY, not pre-registered): does the variance along the disease direction cause D?

Weeks 1-2 point to one chain: fine-tuning changes embeddings_project a little, the last block turns that into a
high-variance disease axis (the IBD-adapted bodies' PC1, variance 4.3-14.3 along dmu; pre120 has 1.05, on its PC8),
and a head trained by SGD learns a high-variance direction in the first epoch. Then D (Pretrained gains from epoch 1
to 10, IBD-adapted does not) is a matter of learning speed, not of what the bodies know. This script intervenes on
that variance alone and measures what it does to D with real patient-level AUROC.

Set-up: raw layer-5 [CLS] (w1's T0), Pope's head at its own lr, paired seeds 0-9, the w1 estimand (perhead):
D = mean Δ(pre120) - mean over ens1..10 of Δ(ens), Δ = AUROC(epoch 10) - AUROC(epoch 1), patient level.

Each intervention is one invertible linear map per body, fitted on that body's AGP training rows (mean mu,
covariance C, dmu = mean(IBD) - mean(control), u = dmu / ||dmu||, v = u'Cu) and applied to every set:
    f(X) = X + (c - 1) ((X - mu) . w) w            (variance along the unit vector w times c^2, nothing else moves)
Along w = u this keeps the separation along dmu (both the class gap and the spread scale by c) and the information
in the features, and changes only how fast a gradient-trained head picks the direction up.

    cell            body changed   w                                       variance along w becomes
    raw             none           -                                       -
    pre_up_half     pre120         u                                       v_pre (v_ens / v_pre)^0.5
    pre_up          pre120         u                                       v_ens (geometric mean over ens1..10)
    pre_rand        pre120         random unit vector orthogonal to u      v_ens (same added variance, wrong direction)
    ens_down_half   each ens<i>    its own u                               v_i (v_pre / v_i)^0.5
    ens_down        each ens<i>    its own u                               v_pre
    ens_pc          each ens<i>    top PC of C with u projected out         its variance x (v_pre / v_i)
    swap            all            pre_up and ens_down together

Predictions if the variance along the disease direction causes D (written before any run):
    pre_up, ens_down       M = D_raw - D_cell > 0 (D shrinks); the half doses in between
    swap                   D near zero or below it
    pre_rand, ens_pc       M near 0 (controls: the same operation off the disease direction)
    AUROC at epoch 1 rises for the body made faster (pre_up) and falls for the body made slower (ens_down)
Validity (w1's rule): a cell whose changed body loses more than 0.05 AGP hold-out AUROC at epoch 10 against raw is
marked inconclusive. M's 95% CI comes from the same patient resamples for every cell (paired bootstrap).

    python src/w3_direction.py --train --jobs 6     # 550 heads, a few minutes on an 8-core laptop
    python src/w3_direction.py --analyze            # -> results/mech/w3_*, figures/fig_w3_direction.png
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

import gates_common as gc
import w1_mechanism as w1
from e5b_head import predict_ibd, train_head
from gate_eval import patient_resamples, patient_table

E1, E10 = w1.E1, w1.E10
HEAD = w1.HEADS["pope"]
PRE, ADAPTED = gc.PRETRAINED, gc.ADAPTED
CELLS = {"raw": {},
         "pre_up_half": {"pre": ("dmu", 0.5)},
         "pre_up": {"pre": ("dmu", 1.0)},
         "pre_rand": {"pre": ("rand", 1.0)},
         "ens_down_half": {"ens": ("dmu", 0.5)},
         "ens_down": {"ens": ("dmu", 1.0)},
         "ens_pc": {"ens": ("pc", 1.0)},
         "swap": {"pre": ("dmu", 1.0), "ens": ("dmu", 1.0)}}
RAND_SEED = 700
OUT = w1.OUT


def out(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


# --- the interventions ----------------------------------------------------------------------------------------

def body_stats(body):
    """mu, C, unit disease direction u and the variance v along it, on the body's AGP training rows."""
    Xtr, ytr, _ = w1.body_sets(body)
    X = Xtr.astype(np.float64)
    mu, C = X.mean(0), np.cov(X, rowvar=False)
    dmu = X[ytr == 1].mean(0) - X[ytr == 0].mean(0)
    u = dmu / np.linalg.norm(dmu)
    return {"mu": mu, "C": C, "u": u, "v": float(u @ C @ u), "norm_dmu": float(np.linalg.norm(dmu))}


def orth_random(u, seed):
    r = np.random.default_rng(seed).normal(size=len(u))
    r -= (r @ u) * u
    return r / np.linalg.norm(r)


def specs(stats):
    """{cell: {body: (mu, w, c)}} for the bodies each cell changes, plus a table of what each map does."""
    v_pre = stats[PRE]["v"]
    v_ens = float(np.exp(np.mean([np.log(stats[b]["v"]) for b in ADAPTED])))
    out_, rows = {}, []
    for cell, parts in CELLS.items():
        sp = {}
        for side, (kind, alpha) in parts.items():
            for b in ([PRE] if side == "pre" else ADAPTED):
                s = stats[b]
                if side == "pre":
                    target = v_pre * (v_ens / v_pre) ** alpha
                    w = s["u"] if kind == "dmu" else orth_random(s["u"], RAND_SEED)
                else:
                    if kind == "dmu":
                        w, target = s["u"], s["v"] * (v_pre / s["v"]) ** alpha
                    else:                                   # top PC once the disease direction is projected out
                        P = np.eye(len(s["u"])) - np.outer(s["u"], s["u"])
                        lam, U = np.linalg.eigh(P @ s["C"] @ P)
                        w = U[:, -1]
                        target = float(w @ s["C"] @ w) * (v_pre / s["v"]) ** alpha
                var_w = float(w @ s["C"] @ w)
                c = float(np.sqrt(target / var_w))
                sp[b] = (s["mu"], w, c)
                a = s["u"] + (c - 1) * float(w @ s["u"]) * w        # f's linear part is symmetric: u' f = a'
                rows.append({"cell": cell, "body": b, "direction": kind, "alpha": alpha, "c": c, "var_w_before": var_w,
                             "var_w_after": c ** 2 * var_w, "cos_w_u": float(abs(w @ s["u"])), "v_dmu_before": s["v"],
                             "v_dmu_after": float(a @ s["C"] @ a)})
        out_[cell] = sp
    return out_, pd.DataFrame(rows), {"v_pre": v_pre, "v_ens_geomean": v_ens}


def apply_map(X, spec):
    if spec is None:
        return X
    mu, w, c = spec
    X = X.astype(np.float64)
    return (X + (c - 1) * ((X - mu) @ w)[:, None] * w).astype(np.float32)


# --- training -------------------------------------------------------------------------------------------------

def run_head(body, seed, spec):
    torch.set_num_threads(1)
    Xtr, ytr, sets = w1.body_sets(body)
    Xtr, sets = apply_map(Xtr, spec), {k: apply_map(v, spec) for k, v in sets.items()}
    scores = {k: np.empty((2, len(v)), dtype=np.float32) for k, v in sets.items()}

    def record(epoch, h):
        if epoch in (E1, E10):
            for k, v in sets.items():
                scores[k][int(epoch == E10)] = predict_ibd(h, v)

    train_head(Xtr, ytr, HEAD, seed, on_epoch=record)              # paired seeding: torch seed = head seed
    return scores


def score_file(cell):
    return gc.heavy_path(f"w3_scores_{cell}.npz")


def train(seeds, jobs, cells):
    stats = {b: body_stats(b) for b in w1.BODIES}
    sp, table, ref = specs(stats)
    table.to_csv(out("w3_maps.csv"), index=False)
    import w3_direction as m        # by reference, so workers keep their feature caches
    for cell in cells:
        path = score_file(cell)
        if path.exists() and sorted(set(np.load(path)["seeds"].tolist())) == list(seeds):
            print(f"{cell}: cached", flush=True)
            continue
        bodies = w1.BODIES if cell == "raw" else [b for b in w1.BODIES if b in sp[cell]]
        grid = [(b, s) for b in bodies for s in seeds]
        res = Parallel(n_jobs=jobs)(delayed(m.run_head)(b, s, sp[cell].get(b)) for b, s in grid)
        arrays = {"bodies": np.array([b for b, _ in grid]), "seeds": np.array([s for _, s in grid])}
        for k in gc.EVAL_SETS:
            arrays[k] = np.stack([r[k] for r in res])
        np.savez_compressed(path, **arrays)
        print(f"{datetime.now():%H:%M:%S} {cell}: {len(grid)} heads", flush=True)
    out("w3_config.json").write_text(json.dumps({
        "exploratory": True, "head": "pope (E5b recipe, lr 0.01)", "epochs": [E1, E10], "seeds": list(seeds),
        "seeding": "paired", "layer": gc.G["g2"]["layer"], "cells": {k: {s: list(v) for s, v in p.items()}
                                                                      for k, p in CELLS.items()},
        "map": "f(X) = X + (c - 1) ((X - mu) . w) w, fitted on the body's AGP training rows",
        "random_direction_seed": RAND_SEED, **ref}, indent=2))


# --- analysis -------------------------------------------------------------------------------------------------

def merged(cell, raw):
    """Score arrays of a cell: the raw heads, with the changed bodies' heads swapped in."""
    if cell == "raw":
        return raw
    z = np.load(score_file(cell))
    idx = {(str(b), int(s)): i for i, (b, s) in enumerate(zip(z["bodies"], z["seeds"]))}
    out_ = {"bodies": raw["bodies"], "seeds": raw["seeds"]}
    for k in gc.EVAL_SETS:
        a = raw[k].copy()
        for i, (b, s) in enumerate(zip(raw["bodies"], raw["seeds"])):
            j = idx.get((str(b), int(s)))
            if j is not None:
                a[i] = z[k][j]
        out_[k] = a
    return out_


def analyze(cells, n_boot):
    rz = np.load(score_file("raw"))
    raw = {k: rz[k] for k in rz.files}
    zs = {c: merged(c, raw) for c in cells}
    rows, cons = [], []
    for set_name in w1.TEST_SETS + ["agp_holdout"]:
        y, g = gc.set_labels_groups(set_name)
        _, plab = patient_table(y, g)
        draws = None if set_name == "agp_holdout" else patient_resamples(plab, n_boot, gc.G["boot_seed"])
        point, boot = {}, {}
        for c in cells:
            A, E, Ab, Eb, _ = w1.set_aurocs(zs[c], set_name, draws)
            dp, di = w1.estimands(A, E)["perhead"]
            point[c] = (dp.mean(), di.mean())
            r = {"cell": c, "set": set_name, "D": float(dp.mean() - di.mean()), "mean_delta_pre": float(dp.mean()),
                 "mean_delta_ibd": float(di.mean()), "auroc_e1_pre": float(A[0, :, 0].mean()),
                 "auroc_e10_pre": float(A[0, :, 1].mean()), "auroc_e1_ibd": float(A[1:, :, 0].mean()),
                 "auroc_e10_ibd": float(A[1:, :, 1].mean()), "n_patients": len(plab), "n_pos": int(plab.sum())}
            if draws is not None:
                bp, bi = w1.estimands(Ab, Eb)["perhead"]
                boot[c] = (bp.mean(-1), bi.mean(-1))
                r["ci_lo"], r["ci_hi"] = (float(v) for v in np.percentile(boot[c][0] - boot[c][1], [2.5, 97.5]))
            rows.append(r)
        if draws is None:
            continue
        D = lambda p: p[0] - p[1]
        for c in cells:
            if c == "raw":
                continue
            m_b = D(boot["raw"]) - D(boot[c])
            dpre_b, dibd_b = boot[c][0] - boot["raw"][0], boot[c][1] - boot["raw"][1]
            cons.append({"cell": c, "set": set_name, "M": float(D(point["raw"]) - D(point[c])),
                         "M_lo": float(np.percentile(m_b, 2.5)), "M_hi": float(np.percentile(m_b, 97.5)),
                         "change_delta_pre": float(point[c][0] - point["raw"][0]),
                         "change_delta_pre_lo": float(np.percentile(dpre_b, 2.5)),
                         "change_delta_pre_hi": float(np.percentile(dpre_b, 97.5)),
                         "change_delta_ibd": float(point[c][1] - point["raw"][1]),
                         "change_delta_ibd_lo": float(np.percentile(dibd_b, 2.5)),
                         "change_delta_ibd_hi": float(np.percentile(dibd_b, 97.5))})
    d, con = pd.DataFrame(rows), pd.DataFrame(cons)
    dom = d[d["set"] == "agp_holdout"].set_index("cell")
    drop = pd.DataFrame({"drop_pre": dom.loc["raw", "auroc_e10_pre"] - dom["auroc_e10_pre"],
                         "drop_ibd": dom.loc["raw", "auroc_e10_ibd"] - dom["auroc_e10_ibd"]})
    drop["valid"] = drop.max(axis=1) <= 0.05
    d["valid"] = d["cell"].map(drop["valid"])
    con["valid"] = con["cell"].map(drop["valid"])
    d.to_csv(out("w3_d.csv"), index=False)
    con.to_csv(out("w3_m.csv"), index=False)
    drop.reset_index().to_csv(out("w3_validity.csv"), index=False)
    return d, con, drop


# --- report ---------------------------------------------------------------------------------------------------

def figure(con, n_boot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"         # disease direction: pre side, ens side; controls
    color = {"pre_up_half": BLUE, "pre_up": BLUE, "ens_down_half": ORANGE, "ens_down": ORANGE, "swap": INK,
             "pre_rand": GRAY, "ens_pc": GRAY}
    cells = [c for c in CELLS if c != "raw" and c in set(con["cell"])]
    sets = [s for s in ("hmp2", "risk_ileum", "risk_rectum", "hv") if s in set(con["set"])]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.2 * len(sets), 4.3), sharey=True, facecolor=SURFACE,
                             squeeze=False)
    for ax, s in zip(axes[0], sets):
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, lw=0.8)
        r = con[con["set"] == s].set_index("cell").reindex(cells)
        x = np.arange(len(cells))
        for i, c in enumerate(cells):
            hollow = c.endswith("_half")
            ax.errorbar(x[i], r.loc[c, "M"], yerr=[[r.loc[c, "M"] - r.loc[c, "M_lo"]], [r.loc[c, "M_hi"] - r.loc[c, "M"]]],
                        fmt="o", ms=6, lw=1.6, color=color[c], mfc=SURFACE if hollow else color[c], mec=color[c],
                        mew=1.4)
            if not bool(r.loc[c, "valid"]):
                ax.scatter(x[i], r.loc[c, "M"], marker="x", s=40, lw=1.4, color=INK, zorder=5)
        ax.set_xticks(x, cells, rotation=40, ha="right")
        ax.set_title(gc.SET_NAMES[s], loc="left", fontsize=9.5, color=INK)
    axes[0, 0].set_ylabel("M = D(raw) - D(intervention)", fontsize=8.5, color=INK2)
    fig.suptitle("Week 3 (exploratory): variance along the disease direction, changed alone", x=0.01, ha="left",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.015, f"M > 0: the intervention shrinks D. Blue: pre120 made faster; orange: ens1-10 made slower "
             f"(hollow: half dose); black: both; gray: same map off the disease direction. Bars: 95% CI, "
             f"{n_boot:,} paired patient resamples. x: AGP hold-out AUROC fell > 0.05.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    (gc.ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(gc.ROOT / "figures" / "fig_w3_direction.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summary(d, con, drop, maps, n_boot):
    cfg = json.loads(out("w3_config.json").read_text())
    L = ["# Week 3 (EXPLORATORY): variance along the disease direction, changed alone", "",
         f"Raw layer-5 [CLS], Pope's head, paired seeds 0-{len(cfg['seeds']) - 1}, perhead estimand. "
         f"v_pre = {cfg['v_pre']:.3g}, v_ens (geometric mean) = {cfg['v_ens_geomean']:.3g}. "
         f"95% CIs from {n_boot:,} patient resamples, the same draws for every cell.", "",
         "## M = D(raw) - D(cell)", "",
         "| cell | set | D | M [95% CI] | change in Δ pre120 | change in mean Δ ens | valid |", "|---|---|---|---|---|---|---|"]
    dd = d.set_index(["cell", "set"])
    for r in con.itertuples():
        L.append(f"| {r.cell} | {r.set} | {dd.loc[(r.cell, r.set), 'D']:+.3f} | {r.M:+.3f} [{r.M_lo:+.3f}, {r.M_hi:+.3f}] | "
                 f"{r.change_delta_pre:+.3f} [{r.change_delta_pre_lo:+.3f}, {r.change_delta_pre_hi:+.3f}] | "
                 f"{r.change_delta_ibd:+.3f} [{r.change_delta_ibd_lo:+.3f}, {r.change_delta_ibd_hi:+.3f}] | "
                 f"{'yes' if r.valid else 'NO'} |")
    L += ["", "## Real AUROC (patient level, mean over seeds; ens = mean over ens1..10)", "",
          "| cell | set | pre120 e1 | pre120 e10 | ens e1 | ens e10 | D [95% CI] |", "|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        ci = f" [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" if pd.notna(getattr(r, "ci_lo", np.nan)) else ""
        L.append(f"| {r.cell} | {r.set} | {r.auroc_e1_pre:.3f} | {r.auroc_e10_pre:.3f} | {r.auroc_e1_ibd:.3f} | "
                 f"{r.auroc_e10_ibd:.3f} | {r.D:+.3f}{ci} |")
    L += ["", "## Validity (AGP hold-out AUROC at epoch 10, drop against raw)", "", "| cell | pre120 | ens | valid |",
          "|---|---|---|---|"]
    for c, r in drop.iterrows():
        L.append(f"| {c} | {r.drop_pre:+.3f} | {r.drop_ibd:+.3f} | {'yes' if r.valid else 'NO'} |")
    L += ["", "## The maps (c and variance along w, AGP training rows)", "",
          "| cell | body | w | c | var along w: before | after | variance along dmu after |", "|---|---|---|---|---|---|---|"]
    for r in maps.itertuples():
        L.append(f"| {r.cell} | {r.body} | {r.direction} | {r.c:.3f} | {r.var_w_before:.3g} | {r.var_w_after:.3g} | "
                 f"{r.v_dmu_after:.3g} |")
    out("w3_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=len(gc.G["g2"]["seeds"]))
    ap.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    ap.add_argument("--n-boot", type=int, default=gc.G["n_boot"])
    a = ap.parse_args()
    cells = ["raw"] + [c for c in a.cells if c != "raw"]
    if a.train:
        train(list(range(a.seeds)), a.jobs, cells)
    if a.analyze:
        d, con, drop = analyze(cells, a.n_boot)
        figure(con, a.n_boot)
        summary(d, con, drop, pd.read_csv(out("w3_maps.csv")), a.n_boot)
        print(out("w3_summary.md").read_text())


if __name__ == "__main__":
    main()
