"""Week 1 of the post-gate plan (EXPLORATORY, not pre-registered): one D, scale-matched transforms, rotation test.

Three questions, all on the cached layer-5 [CLS] features and the G2 set-up (Pope's head trained on the AGP rows
outside the grouped hold-out fold, Δ = patient-level AUROC(epoch 10) − AUROC(epoch 1), D = mean Δ(Pretrained) −
mean Δ(IBD-adapted)):

1  Why do the two gate runs give different D on HMP2 (+0.118 on claude/project-thread-dumkvt, +0.141 on
   claude/project-thread-ddhgs6)? They differ in how "IBD-adapted" is summarised and in how heads are seeded:
     estimands  single    seed s on ens{s+1} only (dumkvt G2)
                ensemble  mean P(IBD) over the heads on ens1..ens10 at seed s, then AUROC (ddhgs6 G2)
                perhead   AUROC of every head on ens1..ens10 at seed s, Δ averaged over the 10 bodies (proposed)
     seeding    paired    torch seed s on every body (same init and batch order on pre120 and ens*)
                offset    1000 x index(body in e5b_head.ALL_MODELS) + s (E5b's and ddhgs6's scheme)
   All estimands come from the same heads (11 bodies x 10 seeds, both seedings), so their gap is seen directly, next
   to the seed-to-seed spread. paired/single must reproduce dumkvt's G2 numbers exactly (a built-in check).

2  Do T1-T3 still remove D when every transform has the same RMS norm? ddhgs6's T1 scaled features to mean norm 1
   while z-score and ZCA give about sqrt(d), so scale and shape were confounded. Here every transformed set is
   rescaled so that sqrt(mean ||x||^2) over the training rows is sqrt(d) (raw features are already close; the
   geometry table gives the exact values):
     T0 raw (unchanged)   T1 centre + one scalar   T2 z-score   T3 ZCA, eps = 1e-3 x mean eigenvalue
     R  centre + random rotation (Haar, seed 500 + s)            RZ random rotation, then z-score
   T1 does two things at once: it removes the mean and it scales the centred variation up by c = sqrt(d) / RMS of
   the centred rows. Two follow-ups split them (not scale matched, by design):
     T1c centre only (x - mu)                                    T1v keep the mean, scale the variation: mu + c (x - mu)
   Validity (the plan's rule): if a transform lowers the in-domain (AGP hold-out) patient AUROC at epoch 10 by more
   than 0.05 against T0 with the same head, for either model, its D is marked inconclusive. The mean AUROC at epochs
   1 and 10 is reported too, so a D that vanishes because both models fall to chance is visible.

3  Is the effect tied to the coordinate axes? z-score rescales each axis; a random rotation mixes the axes without
   changing the spectrum. If RZ removes less of D than T2 does, the original axes matter. Heads: pope (E5b recipe:
   MLP, input dropout 0.2), mlp_nodrop, linear (E5b's linear: dropout 0.2), linear_nodrop. Input dropout is the
   only axis-aligned part of the head (the N(0, 0.02) init is rotation invariant in distribution), so without
   dropout R and T1 differ only by noise: a built-in check.

4  Is it the speed of learning? T1v removes D by scaling up the variation the head sees, which acts like a larger
   learning rate. Direct test on raw features (T0): Pope's head with lr x3 (pope_lr3x) and x10 (pope_lr10x), nothing
   else changed. If D shrinks as lr grows, the epoch-1-vs-10 flip depends on how fast the head learns.

    python src/w1_mechanism.py --train --jobs 6     # about 15-25 min on an 8-core laptop; scores -> heavy dir
    python src/w1_mechanism.py --analyze            # -> results/mech/w1_*, figures/fig_w1_transforms.png
--seeds, --heads, --transforms and --n-boot exist for the smoke test.
"""
import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

import gates_common as gc
from e5b_head import ALL_MODELS, POPE, predict_ibd, train_head
from gate_eval import auroc_rows, boot_auroc_rows, patient_means, patient_resamples, patient_table

E1, E10 = gc.G["g2"]["delta_epochs"]
EPOCHS = E10      # SGD without a schedule: a head's epochs 1..10 are the same as in G2's 20-epoch run
BODIES = [gc.PRETRAINED] + gc.ADAPTED
HEADS = {"pope": replace(POPE, epochs=EPOCHS),
         "mlp_nodrop": replace(POPE, epochs=EPOCHS, dropout=0.0),
         "linear": replace(POPE, epochs=EPOCHS, kind="linear"),
         "linear_nodrop": replace(POPE, epochs=EPOCHS, kind="linear", dropout=0.0)}
LR_HEADS = {"pope_lr3x": replace(POPE, epochs=EPOCHS, lr=3 * POPE.lr),     # trained on T0 only
            "pope_lr10x": replace(POPE, epochs=EPOCHS, lr=10 * POPE.lr)}
ALL_HEADS = {**HEADS, **LR_HEADS}
TRANSFORMS = ["T0", "T1", "T1c", "T1v", "T2", "T3", "R", "RZ"]
SCALE_MATCHED = ["T1", "T2", "T3", "R", "RZ"]
TEST_SETS = ["hmp2", "risk_ileum", "risk_rectum", "hv"]
ESTIMANDS = ["single", "perhead", "ensemble"]
CONTRASTS = [("T1", "T0"), ("T2", "T0"), ("T3", "T0"), ("T2", "T3"), ("RZ", "T2"), ("R", "T1"), ("T1c", "T0"),
             ("T1v", "T0"), ("T1", "T1c")]
OUT = gc.ROOT / "results" / "mech"


def out(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


# --- features and transforms ----------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def cls5(body, cohort):
    """Layer-5 [CLS] (n, 200) float32. Keeps only this slice: the full caches of 11 bodies would not fit 6 workers
    in 8 GB."""
    x = np.ascontiguousarray(gc.last_cls(body, cohort))
    gc.cached_states.cache_clear()
    return x


def body_sets(body):
    tr, _ = gc.agp_split()
    sets = {}
    for name in gc.EVAL_SETS:
        cohort, rows = gc.set_rows(name)
        sets[name] = cls5(body, cohort)[rows]
    return cls5(body, "agp_ibd")[tr], gc.labels("agp_ibd")[tr], sets


def haar(d, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q * np.sign(np.diag(r))


def transform(name, seed):
    """None for T0, else fit(X_train) -> apply. Outputs of SCALE_MATCHED transforms have RMS norm sqrt(d) on the
    training rows; T1c and T1v are the two halves of T1 (see the module docstring)."""
    if name == "T0":
        return None

    def fit(Xtr):
        Xtr = Xtr.astype(np.float64)
        d = Xtr.shape[1]
        mu = Xtr.mean(0)
        W = haar(d, 500 + seed) if name in ("R", "RZ") else np.eye(d)
        if name in ("T1", "T1c", "T1v", "R"):
            sd = np.ones(d)
        elif name in ("T2", "RZ"):
            sd = ((Xtr - mu) @ W).std(0)
            sd[sd < 1e-12] = 1.0
        elif name == "T3":
            lam, U = np.linalg.eigh(np.cov(Xtr - mu, rowvar=False))
            lam = np.clip(lam, 0, None)
            W, sd = (U / np.sqrt(lam + 1e-3 * lam.mean())) @ U.T, np.ones(d)
        else:
            raise ValueError(name)
        g = lambda X: ((X.astype(np.float64) - mu) @ W) / sd
        scale = np.sqrt(d) / np.sqrt((g(Xtr) ** 2).sum(1).mean())
        if name == "T1c":
            return g
        if name == "T1v":
            return lambda X: mu + g(X) * scale
        return lambda X: g(X) * scale
    return fit


def apply(tname, seed, Xtr, sets):
    f = transform(tname, seed)
    if f is not None:
        f = f(Xtr)
        Xtr, sets = f(Xtr), {k: f(v) for k, v in sets.items()}
    return Xtr.astype(np.float32), {k: v.astype(np.float32) for k, v in sets.items()}


def geometry():
    """RMS norm, norm of the mean, participation ratio and top-eigenvalue share of each transform's training
    features (seed 0)."""
    rows = []
    for b in BODIES:
        Xtr, _, _ = body_sets(b)
        for t in TRANSFORMS:
            Z, _ = apply(t, 0, Xtr, {})
            Z = Z.astype(np.float64)
            lam = np.clip(np.linalg.eigvalsh(np.cov(Z, rowvar=False)), 0, None)
            rows.append({"body": b, "transform": t, "rms_norm": float(np.sqrt((Z ** 2).sum(1).mean())),
                         "mean_norm": float(np.linalg.norm(Z.mean(0))),
                         "participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum()),
                         "top_eigenvalue_frac": float(lam.max() / lam.sum())})
    return pd.DataFrame(rows)


# --- training -------------------------------------------------------------------------------------------------

def torch_seed(body, seed, seeding):
    return seed if seeding == "paired" else 1000 * ALL_MODELS.index(body) + seed


def run_head(body, seed, tname, head, seeding):
    torch.set_num_threads(1)
    Xtr, ytr, sets = body_sets(body)
    Xtr, sets = apply(tname, seed, Xtr, sets)
    scores = {k: np.empty((2, len(v)), dtype=np.float32) for k, v in sets.items()}

    def record(epoch, h):
        if epoch in (E1, E10):
            for k, v in sets.items():
                scores[k][int(epoch == E10)] = predict_ibd(h, v)

    train_head(Xtr, ytr, ALL_HEADS[head], torch_seed(body, seed, seeding), on_epoch=record)
    return scores


def cells(transforms, heads):
    """(transform, head, seeding): every transform x head with paired seeds, the lr heads on T0 only, plus T0/pope
    with offset seeds."""
    c = [(t, h, "paired") for t in transforms for h in heads if h in HEADS]
    c += [("T0", h, "paired") for h in heads if h in LR_HEADS and "T0" in transforms]
    if "T0" in transforms and "pope" in heads:
        c.append(("T0", "pope", "offset"))
    return c


def score_file(t, h, s):
    return gc.heavy_path(f"w1_scores_{t}_{h}_{s}.npz")


def train(transforms, heads, seeds, jobs):
    for t, h, s in cells(transforms, heads):
        path = score_file(t, h, s)
        if path.exists():
            z = np.load(path)
            if sorted(set(z["seeds"].tolist())) == list(seeds):
                print(f"{t} {h} {s}: cached", flush=True)
                continue
        grid = [(b, sd) for b in BODIES for sd in seeds]
        import w1_mechanism as m      # by reference, so each worker keeps its own feature cache across heads
        res = Parallel(n_jobs=jobs)(delayed(m.run_head)(b, sd, t, h, s) for b, sd in grid)
        arrays = {"bodies": np.array([b for b, _ in grid]), "seeds": np.array([sd for _, sd in grid])}
        for k in gc.EVAL_SETS:
            arrays[k] = np.stack([r[k] for r in res])            # (heads, 2 = epochs E1/E10, n)
        np.savez_compressed(path, **arrays)
        print(f"{datetime.now():%H:%M:%S} {t} {h} {s}: {len(grid)} heads", flush=True)
    out("w1_config.json").write_text(json.dumps({
        "exploratory": True, "heads": {k: asdict(v) for k, v in ALL_HEADS.items()}, "transforms": transforms,
        "bodies": BODIES, "seeds": list(seeds), "delta_epochs": [E1, E10], "layer": gc.G["g2"]["layer"],
        "torch_seed": {"paired": "seed", "offset": "1000 * index(body in e5b_head.ALL_MODELS) + seed"},
        "rotation_seed": "500 + seed", "zca_eps": "1e-3 x mean eigenvalue", "target_rms_norm": "sqrt(d)"}, indent=2))


# --- statistics -----------------------------------------------------------------------------------------------

def estimands(A, E):
    """{estimand: (Δpre (..., S), Δibd (..., S))} from per-head AUROC A (..., B, S, 2) and ensemble AUROC E (..., S, 2).
    Leading axes (bootstrap draws) are carried through."""
    dpre = A[..., 0, :, 1] - A[..., 0, :, 0]
    dens = A[..., 1:, :, 1] - A[..., 1:, :, 0]                    # (..., 10, S)
    S = dpre.shape[-1]
    return {"single": (dpre, dens[..., np.arange(S) % 10, np.arange(S)]),
            "perhead": (dpre, dens.mean(-2)),
            "ensemble": (dpre, E[..., 1] - E[..., 0])}


def set_aurocs(z, set_name, draws):
    """Patient-level AUROC at E1/E10 of every head (B, S, 2) and of the seed-wise ensemble of ens* (S, 2), and the
    same on each bootstrap draw (n_boot, ...)."""
    seeds = sorted(set(z["seeds"].tolist()))
    idx = {(str(b), int(s)): i for i, (b, s) in enumerate(zip(z["bodies"], z["seeds"]))}
    y, g = gc.set_labels_groups(set_name)
    codes, plab = patient_table(y, g)
    P, B, S = len(plab), len(BODIES), len(seeds)
    X = z[set_name][[idx[(b, s)] for b in BODIES for s in seeds]].astype(np.float64)   # (B*S, 2, n)
    n = X.shape[-1]
    ens = X.reshape(B, S, 2, n)[1:].mean(0)                                              # (S, 2, n)
    pm_ = patient_means(np.concatenate([X.reshape(-1, n), ens.reshape(-1, n)]), codes, P)
    k = B * S * 2
    a = auroc_rows(plab, pm_)
    A, E = a[:k].reshape(B, S, 2), a[k:].reshape(S, 2)
    if draws is None:
        return A, E, None, None, plab
    bo = boot_auroc_rows(pm_, plab, draws)
    return A, E, bo[:, :k].reshape(-1, B, S, 2), bo[:, k:].reshape(-1, S, 2), plab


def analyze_cell(t, h, s, n_boot):
    z = np.load(score_file(t, h, s))
    rows, boots = [], {}
    for set_name in TEST_SETS + ["agp_holdout"]:
        y, g = gc.set_labels_groups(set_name)
        _, plab = patient_table(y, g)
        draws = None if set_name == "agp_holdout" else patient_resamples(plab, n_boot, gc.G["boot_seed"])
        A, E, Ab, Eb, plab = set_aurocs(z, set_name, draws)
        point = estimands(A, E)
        bootd = None if draws is None else estimands(Ab, Eb)
        for est in ESTIMANDS:
            dp, di = point[est]
            ibd_auc = E if est == "ensemble" else A[1:]
            r = {"transform": t, "head": h, "seeding": s, "estimand": est, "set": set_name,
                 "D": float(dp.mean() - di.mean()), "mean_delta_pre": float(dp.mean()),
                 "mean_delta_ibd": float(di.mean()), "sd_delta_pre": float(dp.std(ddof=1)),
                 "sd_delta_ibd": float(di.std(ddof=1)), "seeds_pre_up": int((dp > 0).sum()),
                 "seeds_ibd_down": int((di < 0).sum()),
                 "auroc_e1_pre": float(A[0, :, 0].mean()), "auroc_e10_pre": float(A[0, :, 1].mean()),
                 "auroc_e1_ibd": float(ibd_auc[..., 0].mean()), "auroc_e10_ibd": float(ibd_auc[..., 1].mean()),
                 "n_patients": len(plab), "n_seeds": len(dp)}
            if bootd is not None:
                bp, bi = bootd[est]
                bd = bp.mean(-1) - bi.mean(-1)
                r["ci_lo"], r["ci_hi"] = (float(v) for v in np.percentile(bd, [2.5, 97.5]))
                boots[(t, h, s, est, set_name)] = bd
            rows.append(r)
    return rows, boots


def analyze(transforms, heads, n_boot):
    rows, boots = [], {}
    for c in cells(transforms, heads):
        r, b = analyze_cell(*c, n_boot)
        rows += r
        boots.update(b)
    d = pd.DataFrame(rows)
    # validity: in-domain (AGP hold-out) patient AUROC at epoch 10 against T0 with the same head (lr heads: against
    # T0 with Pope's head), per model
    dom = d[(d["set"] == "agp_holdout") & (d["estimand"] == "perhead") & (d["seeding"] == "paired")].copy()
    base = dom[(dom["transform"] == "T0") & dom["head"].isin(list(HEADS))].set_index("head")
    ref = dom["head"].where(~dom["head"].isin(list(LR_HEADS)), "pope")
    dom["drop_pre"] = ref.map(base.auroc_e10_pre) - dom.auroc_e10_pre
    dom["drop_ibd"] = ref.map(base.auroc_e10_ibd) - dom.auroc_e10_ibd
    dom["valid"] = dom[["drop_pre", "drop_ibd"]].max(axis=1).fillna(0) <= 0.05
    valid = dom.set_index(["transform", "head"]).valid.to_dict()
    d["valid"] = [bool(valid.get((t, h), True)) for t, h in zip(d["transform"], d["head"])]
    d.to_csv(out("w1_d.csv"), index=False)
    dom = dom[["transform", "head", "auroc_e1_pre", "auroc_e10_pre", "auroc_e1_ibd", "auroc_e10_ibd", "drop_pre",
               "drop_ibd", "valid"]]
    dom.to_csv(out("w1_validity.csv"), index=False)
    key = lambda t, h, st: d[(d["transform"] == t) & (d["head"] == h) & (d["seeding"] == "paired") &
                             (d["estimand"] == "perhead") & (d["set"] == st)].D.iloc[0]
    pairs = [(h, f"D({a}) - D({b})", (a, h), (b, h)) for h in heads if h in HEADS for a, b in CONTRASTS]
    pairs += [(h, f"D(T0, {h}) - D(T0, pope)", ("T0", h), ("T0", "pope")) for h in heads if h in LR_HEADS]
    con = []
    for h, label, (ta, ha), (tb, hb) in pairs:
        for st in TEST_SETS:
            ka, kb = (ta, ha, "paired", "perhead", st), (tb, hb, "paired", "perhead", st)
            if ka in boots and kb in boots:      # same patient draws for every cell: a paired bootstrap
                lo, hi = np.percentile(boots[ka] - boots[kb], [2.5, 97.5])
                con.append({"head": h, "contrast": label, "set": st, "diff": key(ta, ha, st) - key(tb, hb, st),
                            "ci_lo": lo, "ci_hi": hi})
    con = pd.DataFrame(con, columns=["head", "contrast", "set", "diff", "ci_lo", "ci_hi"])
    con.to_csv(out("w1_contrasts.csv"), index=False)
    geo = geometry()
    geo.to_csv(out("w1_geometry.csv"), index=False)
    return d, dom, con, geo


# --- report ---------------------------------------------------------------------------------------------------

def fmt(r):
    ci = f" [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]" if pd.notna(r.get("ci_lo", np.nan)) else ""
    return f"{r['D']:+.3f}{ci}"


def figure(d, n_boot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    colors = dict(zip(HEADS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))   # validated palette (gates_report)
    q = d[(d["seeding"] == "paired") & (d["estimand"] == "perhead")]
    sets = [s for s in ("hmp2", "risk_ileum", "risk_rectum") if s in set(q["set"])]
    ts = [t for t in TRANSFORMS if t in set(q["transform"])]
    hs = [h for h in HEADS if h in set(q["head"])]
    fig, axes = plt.subplots(1, len(sets), figsize=(max(4.4, 0.75 * len(ts)) * len(sets), 4.0), sharey=True, facecolor=SURFACE,
                             squeeze=False)
    for ax, s in zip(axes[0], sets):
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, lw=0.8)
        for j, h in enumerate(hs):
            r = q[(q["set"] == s) & (q["head"] == h)].set_index("transform").reindex(ts)
            x = np.arange(len(ts)) + (j - (len(hs) - 1) / 2) * 0.17
            ax.errorbar(x, r.D, yerr=[r.D - r.ci_lo, r.ci_hi - r.D], fmt="o", ms=5, lw=1.5, color=colors[h],
                        mec=SURFACE, mew=1, label=h)
            bad = ~r.valid.astype(bool).to_numpy()
            ax.scatter(x[bad], r.D[bad], marker="x", s=36, lw=1.4, color=INK, zorder=5)
        ax.set_xticks(range(len(ts)), ts)
        ax.set_title(gc.SET_NAMES[s], loc="left", fontsize=9.5, color=INK)
    axes[0, 0].set_ylabel("D, patient level (per-head estimand)", fontsize=8.5, color=INK2)
    hd, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(hd, lb, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=len(hs),
               labelcolor=INK, handletextpad=0.3, columnspacing=1.6)
    fig.suptitle("Week 1 (exploratory): D under scale-matched transforms, four heads", x=0.01, ha="left",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.015, "T1, T2, T3, R, RZ rescaled to RMS norm sqrt(d) on the AGP training rows; T0 raw; T1c, T1v "
             "are T1's halves. Bars: 95% CI, "
             f"{n_boot:,} patient resamples. x: AGP hold-out AUROC fell > 0.05 against T0 (inconclusive).", fontsize=7.5,
             color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    (gc.ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(gc.ROOT / "figures" / "fig_w1_transforms.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summary(d, dom, con, geo, n_boot):
    L = ["# Week 1 (EXPLORATORY): one D, scale-matched transforms, rotation test", "",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/w1_mechanism.py`. Not pre-registered; nothing here "
         f"changes prereg-v1. Patient-level AUROC; 95% CI from {n_boot:,} patient resamples._", "",
         "## 1. D by estimand and seeding (T0, Pope's head)", "",
         "| seeding | estimand | HMP2 | RISK ileum | RISK rectum | Halfvarson | HMP2 sd of Δ over seeds: Pre / IBD |",
         "|---|---|---|---|---|---|---|"]
    t0 = d[(d["transform"] == "T0") & (d["head"] == "pope")]
    for s in ("paired", "offset"):
        for e in ESTIMANDS:
            g = t0[(t0["seeding"] == s) & (t0["estimand"] == e)].set_index("set")
            if len(g):
                L.append(f"| {s} | {e} | " + " | ".join(fmt(g.loc[k]) for k in TEST_SETS) +
                         f" | {g.loc['hmp2', 'sd_delta_pre']:.3f} / {g.loc['hmp2', 'sd_delta_ibd']:.3f} |")
    L += ["", "## 2. D under scale-matched transforms (paired seeds, per-head estimand)", ""]
    q = d[(d["seeding"] == "paired") & (d["estimand"] == "perhead")]
    for h in [x for x in HEADS if x in set(q["head"])]:
        L += [f"**Head: {h}**", "",
              "| transform | HMP2 | RISK ileum | RISK rectum | Halfvarson | HMP2 AUROC e1→e10 Pre / IBD | "
              "AGP hold-out e10 Pre / IBD (change vs T0) | valid |", "|---|---|---|---|---|---|---|---|"]
        for t in [x for x in TRANSFORMS if x in set(q["transform"])]:
            g = q[(q["head"] == h) & (q["transform"] == t)].set_index("set")
            v = dom[(dom["head"] == h) & (dom["transform"] == t)].iloc[0]
            m = g.loc["hmp2"]
            L.append(f"| {t} | " + " | ".join(fmt(g.loc[k]) for k in TEST_SETS) +
                     f" | {m.auroc_e1_pre:.3f}→{m.auroc_e10_pre:.3f} / {m.auroc_e1_ibd:.3f}→{m.auroc_e10_ibd:.3f} | "
                     f"{v.auroc_e10_pre:.3f} / {v.auroc_e10_ibd:.3f} ({-v.drop_pre:+.3f} / {-v.drop_ibd:+.3f}) | "
                     f"{'yes' if v.valid else 'NO'} |")
        L.append("")
    lr = q[(q["transform"] == "T0") & q["head"].isin(["pope", *LR_HEADS])]
    if lr["head"].isin(list(LR_HEADS)).any():
        L += ["**Learning rate (T0, Pope's head, nothing else changed)**", "",
              "| head | lr | HMP2 | RISK ileum | RISK rectum | Halfvarson | HMP2 AUROC e1→e10 Pre / IBD | "
              "AGP hold-out e10 Pre / IBD (change vs pope T0) | valid |", "|---|---|---|---|---|---|---|---|---|"]
        for h in ["pope", *LR_HEADS]:
            g = lr[lr["head"] == h].set_index("set")
            if not len(g):
                continue
            v = dom[(dom["head"] == h) & (dom["transform"] == "T0")].iloc[0]
            m = g.loc["hmp2"]
            L.append(f"| {h} | {ALL_HEADS[h].lr:g} | " + " | ".join(fmt(g.loc[k]) for k in TEST_SETS) +
                     f" | {m.auroc_e1_pre:.3f}→{m.auroc_e10_pre:.3f} / {m.auroc_e1_ibd:.3f}→{m.auroc_e10_ibd:.3f} | "
                     f"{v.auroc_e10_pre:.3f} / {v.auroc_e10_ibd:.3f} ({-v.drop_pre:+.3f} / {-v.drop_ibd:+.3f}) | "
                     f"{'yes' if v.valid else 'NO'} |")
        L.append("")
    L += ["## 3. Contrasts (paired seeds, per-head estimand, paired bootstrap)", "",
          "| head | contrast | HMP2 | RISK ileum | RISK rectum | Halfvarson |", "|---|---|---|---|---|---|"]
    for (h, c), g in con.groupby(["head", "contrast"], sort=False):
        g = g.set_index("set")
        L.append(f"| {h} | {c} | " + " | ".join(
            f"{g.loc[k, 'diff']:+.3f} [{g.loc[k, 'ci_lo']:+.3f}, {g.loc[k, 'ci_hi']:+.3f}]" if k in g.index else ""
            for k in TEST_SETS) + " |")
    L += ["", "## 4. Geometry of the training features after each transform", "",
          "| transform | RMS norm (mean over bodies) | norm of the mean: pre120 / ens mean | "
          "participation ratio: pre120 / ens mean | top eigenvalue share: pre120 / ens mean |", "|---|---|---|---|---|"]
    for t in [x for x in TRANSFORMS if x in set(geo["transform"])]:
        g = geo[geo["transform"] == t]
        p, e = g[g.body == gc.PRETRAINED].iloc[0], g[g.body != gc.PRETRAINED]
        L.append(f"| {t} | {g.rms_norm.mean():.2f} | {p.mean_norm:.2f} / {e.mean_norm.mean():.2f} | "
                 f"{p.participation_ratio:.1f} / {e.participation_ratio.mean():.1f} | "
                 f"{p.top_eigenvalue_frac:.3f} / {e.top_eigenvalue_frac.mean():.3f} |")
    L += ["", "![Week 1](../../figures/fig_w1_transforms.png)", ""]
    out("w1_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=len(gc.G["g2"]["seeds"]))
    ap.add_argument("--heads", nargs="+", default=list(ALL_HEADS), choices=list(ALL_HEADS))
    ap.add_argument("--transforms", nargs="+", default=TRANSFORMS, choices=TRANSFORMS)
    ap.add_argument("--n-boot", type=int, default=gc.G["n_boot"])
    a = ap.parse_args()
    if a.train:
        train(a.transforms, a.heads, list(range(a.seeds)), a.jobs)
    if a.analyze:
        d, dom, con, geo = analyze(a.transforms, a.heads, a.n_boot)
        figure(d, a.n_boot)
        summary(d, dom, con, geo, a.n_boot)
        print(out("w1_summary.md").read_text())


if __name__ == "__main__":
    main()
